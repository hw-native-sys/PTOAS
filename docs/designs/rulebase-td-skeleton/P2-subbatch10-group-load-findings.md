<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P2 sub-batch 10: group_load findings

> Status: **landed and measured**.  `pto.vmi.group_load` is migrated to the
> rulebase: the bare-`*` row `R_GLOAD_S`, the shared `lowerGroupLoadParts`
> procedure and its helpers in `VMIToVPTOPatternInternals1.cpp`, and the C++
> drive pattern are landed, the hand-written conversion pattern is deleted, and
> every replayed RUN argv is byte-identical to the pre-deletion build.

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `85a337c4b` (the b9 commit).
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the `R_GLOAD_S` row
    and the `CPP_MEMORY_OP_CLASS` entry.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the `GroupLoad` op
    class, the procedure forward declaration and the drive pattern.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals1.cpp` -- the
    shared procedure and its helpers; the hand-written pattern struct is
    deleted.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the drive
    registration; the deleted registration is removed.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals3.cpp` -- the
    b9 free-function forward declarations lose the stray space before `;`.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` --
    the new P4 scope entry.

## 2. Rule, plan and fact

    {"R_GLOAD_S", VMIRuleOpClass::GroupLoad, "*", "GroupLoad", ""}

The deleted pattern read the bound layout only to choose between its contiguous
unit-stride / contiguous-chunk, block-deinterleaved and block-stride f32 plans;
it never used the layout as a dispatch key.  The Layer 2 key is therefore the
bare `*` wildcard and the emission is one `call:<procedure>` step.  The
procedure is the byte-for-byte extraction of the deleted `matchAndRewrite`
body plus its private helpers (`getResultTypes`, `lowerContiguousPath`,
`lowerContiguousUnitStride`, `materializeContiguousUnitStrideChunk`,
`materializeBlockDeinterleavedChunk`, `lowerBlockDeinterleaved`,
`materializeContiguousGroupLoadChunk`, `lowerContiguousChunks`,
`validateBlockF32Shape`, `lowerBlockF32`, `lowerByLayout`).  The former
member functions become file-local free functions; forward declarations keep
them order-independent exactly as the member functions were, and the seven
helpers that called `getTypeConverter()` (or forwarded to one that did) take an
explicit `TypeConverter &`.  The rejection diagnostics (`group_load ...`) are
unchanged.  `lowerByLayout` keeps the original multi-line condition, hoisted
into a named `blockStrideF32Plan` bool only so the changed line satisfies
G.FMT.11-CPP's line regex (no semantic change).

## 3. Verification (measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment (617 files / 792 runs), oracle vs new | **791/792 identical**; the one delta is the pre-existing nondeterministic `vmi_vcvt_fptosi_new_paths_invalid.pto` diagnostic count |
| group_load probes | 10 bind modules (5 valid containing the op, 5 invalid pre-pass included), oracle vs new `-vmi-to-vpto` | **10/10 byte-identical (0 diff lines)** |
| per-rule hit | `-vmi-to-vpto=vmi-rule-emit=shadow` | `R_GLOAD_S` hit on all 5 valid probes |
| generated tables | `--check-cpp-rule-table` | **in sync** |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| handwritten emit | `--check-no-handwritten-emit --phase P4 --registry-dump` | scopeOps=24, **H_op=2, H_sym=2** (the two dense load/store residuals, unchanged); drive entry present, old symbol absent |
| shadow-run | `--shadow-run` | 288/288, 95/95, L1/L2/L3 1.0 (unchanged) |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions (unchanged) |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic (unchanged) |
| lit/vmi_new | `llvm-lit -s -j 64` oracle vs new | **565 / 52 vs 565 / 52**, fail set name-identical |
| lit/vpto | `llvm-lit -s -j 32` oracle vs new | **629 / 1 vs 629 / 1**, name-identical |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=6, **errors=0 warnings=0** |

## 4. Open items

- P2 memory residual after this sub-batch: `group_store` (the 1175-line
  pattern in `VMIToVPTOPatternInternals3.cpp`), plus the two dense load/store
  residual fall-through classes.

## 5. Follow-up: N=1 group-layout completion

The group-layout loop originally enumerated `N = 2, 4, 8` while the shared
`memory_basic` layout domain and the `VMILayoutAttr` verifier already admit
`N = 1`.  The `group_load` generator now consumes the shared
`GROUP_LAYOUT_COUNTS`, `GROUP_LAYOUT_SLOTS` and `GROUP_LAYOUT_STRIDES` instead
of a private tuple.  `N = 1` adds one operation-group divisor and nine
slot/stride spellings for every supported source port: 432 generated rules
across all storage types (packed types stay pointer-only).  Every one of those
graphs reads exactly one element at `offset` and fills exactly one physical
output part at lane zero, so the shared recurrence needs no per-shape branch.

The audited low-precision group-load row count moves from 604 to 640.  The
product test reconstructs that number from the operation-divisor, partial/full
block, and finite layout-label contracts rather than pinning the old literal.
