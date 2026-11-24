<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P4 sub-batch 1: interleave (vintlv / vdintlv) findings

> Status: **landed and measured**.  `pto.vmi.vintlv` and `pto.vmi.vdintlv` are
> migrated to the rulebase: the bare-`*` rows `R_VINTLV_S` / `R_VDINTLV_S`, the
> shared `VMIInterleaveLowering` procedure in
> `VMIToVPTOPatternInternals4.cpp`, and the C++ drive pattern
> `OneToNVMIRuleInterleaveOpPattern` are landed, the hand-written dual-op
> template `OneToNVMIInterleaveOpPattern` is deleted, and every replayed RUN
> argv is byte-identical to the pre-deletion build (modulo the two known
> non-deterministic diagnostic-count cases).

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `acbf3da85` (the P3 b2 commit).
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the two `MemRule` rows
    and the two `CPP_MEMORY_OP_CLASS` entries.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the two
    `VMIRuleOpClass` values, the `VMIInterleaveLowering` forward declaration
    and the drive pattern.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals4.cpp` -- the
    hand-written dual-op pattern became the shared `VMIInterleaveLowering`
    helper (the byte-for-byte move of every private classifier and lowering
    body); no emission statement changed.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the two
    drive registrations; the two deleted registrations are removed.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` -- the
    two new P4 scope entries.

## 2. Rule, plan and fact

    {"R_VINTLV_S", VMIRuleOpClass::Vintlv, "*", "Interleave", ""}
    {"R_VDINTLV_S", VMIRuleOpClass::Vdintlv, "*", "Interleave", ""}

The deleted pattern never used the bound layout as a dispatch key: it read the
five bound layouts (lhs, rhs, mask, low, high), classified the relation into a
lane-stride, contiguous or zero-copy plan, and only then planned the emission.
The only per-op axis was the template parameter (`VMIVintlvOp` vs
`VMIVdintlvOp`), which the rule table carries as the op class exactly like any
other memory row.  Each op therefore has one bare `*` row and one shared
procedure; the classification, every diagnostic string
(`unsupported lane-stride interleave carrier width`,
`failed to bitcast lane-stride interleave inputs/results`,
`physical interleave arity mismatch`, `unsupported interleave layout relation`,
`invalid lane-stride interleave carrier width`,
`zero-copy interleave requires positive input factor`,
`zero-copy vintlv expects input groups with even chunk count`,
`zero-copy vdintlv expects complete input layout groups`,
`zero-copy interleave result arity mismatch`,
`zero-copy interleave part type mismatch`,
`lane-stride interleave expects one physical carrier part`,
`single-chunk interleave ...`) and the three lowering bodies are unchanged.
The drive pattern is the sole registered emitter for both ops.

## 3. Verification (measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment, oracle (`acbf3da85` binary) vs new | 617 files / 793 RUN lines, **791/793 identical**; the two diffs are exactly `vmi_reduction_element_types` and `vmi_vcvt_fptosi_new_paths_invalid` (the known diagnostic-count cases; diff set identical to the P3 b2 arm) |
| golden-bind per-rule IR probe | 105 `bind.*.generic.mlir`, `-vmi-to-vpto=vmi-rule-emit=shadow` | rc/stdout/stderr mismatch **0/105**; **86** distinct rules report `status=hit` |
| golden-lower probe | 105 `lower.*.generic.mlir`, same option | **105/105 identical** |
| synthetic probe, hit | the 6 `vmi_to_vpto_vintlv*`/`vdintlv*` lit cases, shadow trace | `R_VINTLV_S` hit on 3 files, `R_VDINTLV_S` hit on 3 files; emitted IR identical to the oracle on all 6 |
| synthetic probe, rejection | `vmi_vintlv_lane_mismatch_invalid`, `vmi_vintlv_element_mismatch_invalid`, `vmi_vdintlv_lane_mismatch_invalid` | rc / stdout / stderr **identical** on both binaries (covered by the A/B diff) |
| generated tables | `--emit-cpp-rule-table`, `--check-cpp-rule-table` | **in sync** (cast 118 rules / memory 34 rows) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| coverage | `--check-coverage --hand-rows ... --phase P1` | forwardRows=27, phaseMismatches=0, reverseRules=62 (unchanged) |
| handwritten emit P3 | `--check-no-handwritten-emit --phase P3 --registry-dump` | scopeOps=14, **H_op=0, H_sym=0** |
| handwritten emit P4 | `--check-no-handwritten-emit --phase P4 --registry-dump` | scopeOps=**32**, **H_op=2, H_sym=2** (the two dense load/store residuals, unchanged); old symbol 0 hits, new drive entry present |
| shadow-run | `--shadow-run` | 288/288, 95/95, L1/L2/L3 1.0; output files unchanged |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions; output files unchanged |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic; output files unchanged |
| lit/vmi_new | `llvm-lit -s -j 32` | **617 / 565 / 52**, fail set name-identical to the archived DP arm (`only_in_dp = only_in_current = []`) |
| lit/vpto | `llvm-lit -s -j 16` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0 warnings=0** |

The `--check-no-handwritten-emit --registry-dump` run still prints the
pre-existing `required_drive_entry "lowerRule_<RuleId>"` template failures for
the nine P1 cast entries (the tool literal-matches that template); that is the
known limitation recorded in the P2 charter section 3.3-5 and is unrelated to
this sub-batch.  The P3 metrics are honest at 0/0; the P4 metrics stay at the two
documented dense residuals.

## 4. Open items

- P4 sub-batch 2: the mask binary ops (not attempted this round).
- P5: group_reduce / broadcast / spine / reduce* / elementwise / quantize /
  fused (~40+ hand-written patterns).
- Gen A (generate the `VMILayoutSupport*.inc` legality/cost tables from the
  rulebase) remains at 0%.
- The two dense load/store address-illegal / diagnostic fall-throughs
  (`OneToNVMILoadOpPattern`, `OneToNVMIStoreOpPattern`) remain the only
  H_op/H_sym contributors (2/2).
