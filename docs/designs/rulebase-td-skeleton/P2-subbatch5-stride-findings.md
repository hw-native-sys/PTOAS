<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P2 sub-batch 5: stride_load / stride_store findings

> Status: **landed and measured**.  The block-strided memory pair is migrated to
> the rulebase: `R_SLOAD_S` / `R_SSTORE_S` (bare `*` key), the shared
> `lowerStrideLoadParts` / `lowerStrideStoreParts` procedures in
> `VMIToVPTOPatternInternals4.cpp`, and the two C++ drive patterns in
> `VMIRuleEmitter.cpp` are landed, the hand-written conversion patterns are
> deleted, and every replayed RUN argv is byte-identical to the pre-deletion
> build.  Template: [P2-subbatch3-masked-load-gather-expand-load-findings.md](P2-subbatch3-masked-load-gather-expand-load-findings.md).

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `17b78814c` (the b4 commit).
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- `R_SLOAD_S` /
    `R_SSTORE_S` rows, `CPP_MEMORY_OP_CLASS` entries and the `"*"` wildcard
    in `layout_pattern_matches`.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the `StrideLoad` /
    `StrideStore` op classes, the shared `kVMIAddressConstantBitWidth`
    constant (moved from P4), the procedure forward declarations, the `"*"`
    wildcard in `layoutPatternMatches` and the two drive patterns.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals4.cpp` -- the two
    shared procedures; the two hand-written pattern structs are deleted.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the drive
    registrations; the deleted registrations are removed.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` -- the
    two P4 scope entries.

## 2. Rule, plan and fact

    {"R_SLOAD_S",  VMIRuleOpClass::StrideLoad,  "*", "StrideLoad",  ""},
    {"R_SSTORE_S", VMIRuleOpClass::StrideStore, "*", "StrideStore", ""},

Neither deleted pattern read the bound layout: each consumed the converted
physical part lists and emitted one `pto.vsldb` / `pto.vsstb` block-strided
access per part, using `createStrideChunkOffset` and a constant-zero 16-bit
repeat stride.  The Layer 2 key is therefore the bare `*` wildcard, which the
shared `layoutPatternMatches` / `layout_pattern_matches` now accept as
"any layout token" (no existing cast or memory rule declares `"*"`, so the
cast key is unchanged).  The emission is one `call:<procedure>` step.  The
procedures are the byte-for-byte extractions of the deleted pattern bodies, so
the rejection diagnostics (`stride_load requires matching physical result/mask
chunks`, ...) are unchanged.

## 3. Verification (measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment (617 files / 792 runs), oracle vs new | **790/792 identical**; the two deltas are the pre-existing nondeterministic `vmi_reduction_element_types.pto` and `vmi_vcvt_fptosi_new_paths_invalid.pto` diagnostic counts |
| stride probes | the three stride lit cases' pre-pass modules, oracle vs new `-vmi-to-vpto` | **3/3 byte-identical (0 diff lines)** |
| per-rule hit | `-vmi-to-vpto=vmi-rule-emit=shadow` | `R_SLOAD_S` and `R_SSTORE_S` hit |
| generated tables | `--check-cpp-rule-table` | **in sync** |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| handwritten emit | `--check-no-handwritten-emit --phase P4 --registry-dump` | scopeOps=18, **H_op=2, H_sym=2** (the two dense load/store residuals, unchanged) |
| shadow-run | `--shadow-run` | 288/288, 95/95, L1/L2/L3 1.0 (unchanged) |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions (unchanged) |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic (unchanged) |
| lit/vmi_new | `llvm-lit -s -j 64` oracle vs new | **565 / 52 vs 565 / 52**, fail set name-identical |
| lit/vpto | `llvm-lit -s -j 32` oracle vs new | **629 / 1 vs 629 / 1**, name-identical |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0 warnings=0** |

## 4. Open items

- The bare `*` wildcard is now a general "layout-independent op" key.  It is
  used only by the layout-independent memory ops; the shared cast matching is
  unaffected because no cast rule declares it.
- P2 memory residual after this sub-batch: `group_load`, `group_store`,
  `group_broadcast_load`, `scatter`, `interleave_store`, `compress_store`,
  `deinterleave_load`, plus the two dense load/store residual fall-through
  classes.
