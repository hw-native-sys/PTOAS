<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P2 sub-batch 4: masked_store findings

> Status: **landed and measured**.  `pto.vmi.masked_store` is migrated to the
> rulebase: the two memory rule rows `R_MSTORE_LS2`/`R_MSTORE_LS4`
> (lane-stride family) and `R_MSTORE_C` (contiguous class), the shared
> `lowerMaskedStoreParts` procedure in
> `VMIToVPTOPatternInternals3.cpp`, and the C++ drive pattern in
> `VMIRuleEmitter.cpp` are landed, the hand-written conversion pattern is
> deleted, and every replayed RUN argv is byte-identical to the pre-deletion
> build.  Templates: [P2-subbatch3-masked-load-gather-expand-load-findings.md](P2-subbatch3-masked-load-gather-expand-load-findings.md);
> scope plan: [P2-memory-inventory-and-charter.md](P2-memory-inventory-and-charter.md).

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `9401d3da9`.
- Pre-deletion oracle: the `9401d3da9` build of `pto-test-opt` (md5
  `dc8fa0013e0e9d5a9e3251c57407e30f`) and of `libPTOASCompiler.so` (md5
  `8002f53995bd0c21c7defa5532e049ae`), both captured before the edits.
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the three
    `MEMORY_RULES` rows and the `CPP_MEMORY_OP_CLASS` entry.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the `MaskedStore`
    op class, the procedure forward declaration and the
    `OneToNVMIRuleMaskedStoreOpPattern` drive pattern.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals3.cpp` -- the
    shared `lowerMaskedStoreParts` procedure and its helpers; the hand-written
    pattern struct is deleted.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the drive
    registration; the deleted registration is removed.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` -- the
    `pto.vmi.masked_store` P4 scope entry.

## 2. Rule, plan and fact

    {"R_MSTORE_LS2", VMIRuleOpClass::MaskedStore, "ls2", "MaskedStoreLaneStride", "lane_stride"},
    {"R_MSTORE_LS4", VMIRuleOpClass::MaskedStore, "ls4", "MaskedStoreLaneStride", "lane_stride"},
    {"R_MSTORE_C",   VMIRuleOpClass::MaskedStore, "c",   "MaskedStoreContiguous", "contiguous"},

The deleted pattern's `lowerByLayout` dispatched on the value layout:

1. a contiguous lane-stride value whose (lane stride, element width) pair yields
   **both** `getDenseLaneStrideStoreDistToken` and
   `getDenseLaneStrideMaskedStoreMaskGranularity` took `lowerLaneStride`
   (`pto.vsts dist=PK_B16/PK_B32/PK4_B32`);
2. every other layout (unit-stride contiguous, deinterleaved, or a lane-stride
   shape whose pair has no mask granularity, e.g. stride-2 32-bit) took
   `lowerContiguous`, which materializes a value/mask layout conversion to
   contiguous first.

The drive pattern reproduces that exact predicate and selects
`R_MSTORE_LS2`/`R_MSTORE_LS4` or `R_MSTORE_C`; the emission is one
`call:<procedure>` step.  No new step vocabulary is needed.  The procedure is
the byte-for-byte extraction of the deleted `matchAndRewrite` and its private
helpers; it reads no per-op layout fact the deleted code did not already read.

## 3. Verification (all measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment (617 files / 792 runs), oracle vs new | **791/792 identical**; the one delta is the pre-existing nondeterministic `vmi_vcvt_fptosi_new_paths_invalid.pto` diagnostic count (10/10 oracle runs alternate 1/2 errors) |
| masked_store probes | the 12 golden `bind.*.generic.mlir` modules containing `masked_store`, oracle vs new `-vmi-to-vpto` | **12/12 byte-identical (0 diff lines)** |
| per-rule hit | `-vmi-to-vpto=vmi-rule-emit=shadow` over the golden bind corpus | `R_MSTORE_LS2`, `R_MSTORE_LS4`, `R_MSTORE_C` all hit |
| generated tables | `--check-cpp-rule-table` | **in sync** |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| handwritten emit | `--check-no-handwritten-emit --phase P4 --registry-dump` | scopeOps=16, **H_op=2, H_sym=2** (the two dense load/store residuals, unchanged) |
| shadow-run | `--shadow-run` | 288/288, 95/95, L1/L2/L3 1.0 (unchanged) |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions (unchanged) |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic (unchanged) |
| lit/vmi_new | `llvm-lit -s -j 64` oracle vs new | **565 / 52 vs 565 / 52**, fail set name-identical |
| lit/vpto | `llvm-lit -s -j 32` oracle vs new | **629 / 1 vs 629 / 1**, name-identical |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0 warnings=0** |

## 4. Deleted hand-written symbol

| deleted symbol | replaced by |
|---|---|
| `OneToNVMIMaskedStoreOpPattern` (whole pattern, P3) | `lowerMaskedStoreParts` + `OneToNVMIRuleMaskedStoreOpPattern` -> `R_MSTORE_LS2`/`R_MSTORE_LS4`/`R_MSTORE_C` |

## 5. Open items

- The lane-stride family needs two rows (`ls2`/`ls4`) because the shared
  `layoutPatternMatches` trailing-`*` wildcard is a factor/deinterleave wildcard
  (`d2*`) and does not match the bare `ls*` spelling; a general wildcard is a
  separate change.
- P2 memory residual after this sub-batch: `group_load`, `group_store`,
  `group_broadcast_load`, `stride_load`, `stride_store`, `scatter`,
  `interleave_store`, `compress_store`, `deinterleave_load`, plus the two
  dense load/store residual fall-through classes.
