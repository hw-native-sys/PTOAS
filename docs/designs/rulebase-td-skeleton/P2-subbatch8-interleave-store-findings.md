<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P2 sub-batch 8: interleave_store findings

> Status: **landed and measured**.  `pto.vmi.interleave_store` is migrated to
> the rulebase: the bare-`*` row `R_ISTORE_S`, the shared
> `lowerInterleaveStoreParts` procedure and its helpers in
> `VMIToVPTOPatternInternals2.cpp`, and the C++ drive pattern are landed, the
> hand-written conversion pattern is deleted, and every replayed RUN argv is
> byte-identical to the pre-deletion build.

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `6c050e675` (the b7 commit).
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the `R_ISTORE_S` row
    and the `CPP_MEMORY_OP_CLASS` entry.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the
    `InterleaveStore` op class, the procedure forward declaration and the
    drive pattern.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals2.cpp` -- the
    shared procedure and its helpers; the hand-written pattern struct is
    deleted.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the drive
    registration; the deleted registration is removed.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` -- the
    P4 scope entry.

## 2. Rule, plan and fact

    {"R_ISTORE_S", VMIRuleOpClass::InterleaveStore, "*", "InterleaveStore", ""},

The deleted pattern read no bound layout: it chose the direct `pto.vstsx2`
INTLV form or the unaligned `pto.vintlv` + stateful stream from
`isDirectMemoryDistAddressLegal` and the low element type, and emitted one
interleaved store per physical part.  The Layer 2 key is therefore the bare
`*` wildcard and the emission is one `call:<procedure>` step.  The procedure
is the byte-for-byte extraction of the deleted body, so the rejection
diagnostics (`interleave_store requires ...`) are unchanged.

## 3. Verification (measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment (617 files / 792 runs), oracle vs new | **791/792 identical**; the one delta is the pre-existing nondeterministic `vmi_vcvt_fptosi_new_paths_invalid.pto` diagnostic count |
| interleave probes | the `vmi_interleaved_memory_ops` valid and `_invalid` pre-pass modules, oracle vs new `-vmi-to-vpto` | **2/2 byte-identical (0 diff lines)**, rejection path included |
| per-rule hit | `-vmi-to-vpto=vmi-rule-emit=shadow` | `R_ISTORE_S` hit on the valid probe |
| generated tables | `--check-cpp-rule-table` | **in sync** |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| handwritten emit | `--check-no-handwritten-emit --phase P4 --registry-dump` | scopeOps=22, **H_op=2, H_sym=2** (the two dense load/store residuals, unchanged) |
| shadow-run | `--shadow-run` | 288/288, 95/95, L1/L2/L3 1.0 (unchanged) |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions (unchanged) |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic (unchanged) |
| lit/vmi_new | `llvm-lit -s -j 64` oracle vs new | **565 / 52 vs 565 / 52**, fail set name-identical |
| lit/vpto | `llvm-lit -s -j 32` oracle vs new | **629 / 1 vs 629 / 1**, name-identical |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0 warnings=0** |

## 4. Open items

- P2 memory residual after this sub-batch: `group_load`, `group_store`,
  `group_broadcast_load`, plus the two dense load/store residual fall-through
  classes.
