<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P2 sub-batch 11: group_store findings

> Status: **landed and measured**.  `pto.vmi.group_store` is migrated to the
> rulebase: the bare-`*` row `R_GSTORE_S`, the shared `lowerGroupStoreParts`
> procedure and its helpers in `VMIToVPTOPatternInternals3.cpp`, and the C++
> drive pattern are landed, the hand-written conversion pattern is deleted, and
> every replayed RUN argv is byte-identical to the pre-deletion build except the
> pre-existing nondeterministic diagnostic-count case.

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `9757e2b92` (the b10 commit).
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the `R_GSTORE_S` row
    and the `CPP_MEMORY_OP_CLASS` entry.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the `GroupStore` op
    class, the procedure forward declaration and the drive pattern.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals3.cpp` -- the
    shared procedure, its helpers and their forward declarations; the
    hand-written pattern struct is deleted.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the drive
    registration; the deleted registration is removed.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` -- the
    new P4 scope entry.

## 2. Rule, plan and fact

    {"R_GSTORE_S", VMIRuleOpClass::GroupStore, "*", "GroupStore", ""}

The deleted pattern read the bound layout only to classify, inside its own body,
between the scalar, compact, slots=1, slots=8 and general plans; it never used
the layout as a dispatch key.  The Layer 2 key is therefore the bare `*` wildcard
and the emission is one `call:<procedure>` step.  The procedure is the
byte-for-byte extraction of the deleted `matchAndRewrite` body plus its private
helpers: `lowerAlignedPackedByteStore`, `emitPackedByteStoreStream`,
`materializePackedSlots1Group`, `buildPackedSlots1Value`,
`lowerSlots1PackedUnitStride`, `emitPackedSlots1StoreStream`,
`lowerSlots1PointStores`, `emitSlots1PointStore`, `lowerSlots1`,
`lowerScalarGroupStore`, `lowerDeinterleaved2GroupStore`,
`emitDeinterleaved2GroupStorePair`, `emitContiguousGroupStorePart`,
`lowerContiguousGroupStore`, `emitAlignedSlots8Contiguous`,
`lowerSlots8Contiguous`, `emitOneBlockGroupStorePart`,
`lowerOneBlockGroupStore`, `emitAlignedSlots8LaneStride`,
`buildSlots8GroupOffsets`, `materializeLaneStrideStreamValues`,
`buildSlots8StreamAdvances`, `lowerSlots8LaneStride`,
`materializeCompactSmallGroupValue`, `emitAlignedCompactSmallGroupStore`,
`emitUnalignedCompactSmallGroupStore`, `lowerCompactSmallGroupStore`,
`buildPackedByteStoreBlock`, `mergePackedByteStoreBlockPart`,
`buildPackedByteStatefulValue`, `emitPackedByteDirectStore`,
`emitPackedByteStoreBlocks`, `buildPackedByteSelectors`,
`lowerPackedByteSlots8`, `getSlots8FirstVRegType`, `lowerSlots8Dispatch`,
`classifyGroupStoreLayout`, `lowerGeneralGroupStore`,
`lowerGroupStoreByLayout`.

The former member functions become file-local free functions.  A
`VMIGroupStoreOpAdaptor` alias keeps the signatures short; forward declarations
keep them order-independent exactly as the member functions were, and the two
helpers that called `getTypeConverter()`
(`materializeLaneStrideStreamValues`, `materializeCompactSmallGroupValue`) take
an explicit `TypeConverter &`; it is threaded through the seven callers on their
path to `lowerGroupStoreByLayout`.  The rejection diagnostics
(`group_store ...`) are unchanged.

## 3. Verification (measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment (617 files / 793 runs), oracle vs new | **792/793 identical**; the one delta is the pre-existing nondeterministic `ptoas` diagnostic count on `vmi_reduction_element_types.pto` (1 vs 2 `vcadd` lines, both binaries) |
| group_store subset A/B | the 51 cases that mention `group_store` | **87/87 RUN rows byte-identical** (46 valid / 5 invalid) |
| per-rule hit | `-vmi-to-vpto=vmi-rule-emit=shadow` on the valid group_store cases | `R_GSTORE_S` `status=hit`, `part=GroupStore` on 37 of the 46 files whose bind IR reaches the rule path |
| generated tables | `--check-cpp-rule-table` | **in sync** (rule and memory tables) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| handwritten emit | `--check-no-handwritten-emit --phase P4 --registry-dump` | scopeOps=25, **H_op=2, H_sym=2** (the two dense load/store residuals, unchanged); group_store drive entry present, old symbol absent |
| shadow-run | `--shadow-run` | 288/288, 95/95, L1/L2/L3 1.0 (unchanged) |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions (unchanged) |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic (unchanged) |
| lit/vmi_new | `llvm-lit -s -j 32` oracle vs new | **565 / 52 vs 565 / 52**, fail set name-identical |
| lit/vpto | `llvm-lit -s -j 32` oracle vs new | **629 / 1 vs 629 / 1**, name-identical |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0 warnings=0** |

## 4. Open items

- P2 memory residual after this sub-batch: the two dense load/store
  fall-through classes (`OneToNVMILoadOpPattern`, `OneToNVMIOpPattern`) whose
  address-illegal / diagnostic fall-through needs a rule-table absorption
  decision; still the only H_op/H_sym contributors.
- P3 masked (`create_mask` / `ensure_mask_*`), P4 merge/interleave
  (`vintlv` / `vdintlv` / `vor`), P5 reduce/broadcast/spine/fused, and Gen A
  (layout legality/cost table generated from the rulebase) remain.
