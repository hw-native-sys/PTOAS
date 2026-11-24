<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# P8-R4 batch 1 findings: TableGen as the cast and memory rule source

Branch feature/vmi-layout-solver-cost-rework.  Pilot baseline bb6273dd2; this
batch lands as 6a89f5a64 (cast) and 01e9d8482 (memory).

## Landed

* Cast: all 118 S1_RULES rows are now TD records.  32 keep their rich
  VMIEmitRule form; the 86 rows the skeleton had not spelled are
  VMIRuleTableEntry (VMICommon.td), a bypass class Gen A load_rules() does not
  read.  Every record states rulePackedClass, bf16PairGuard, the fastmath
  variants list and groupSlotBf16Variant.
* Memory: VMIMemoryRule plus VMIMemoryRules.td, all 69 MEMORY_RULES rows.
* Schema: six new VMIPackedClass defs (BF16x2ToF4, Bitcast, F32ToDenseFP8,
  FloatToDenseFP8, FloatToInt, IntToFloat); the VMIVariantAxis class and the
  four shared VA_* axis records.
* Commands: --gen-td-rule-table / --check-td-rule-table (118 rows) and
  --gen-td-mem-table / --check-td-mem-table (69 rows).  --cpp-rule-table and
  --cpp-mem-table choose the compared table.

## Byte-identity evidence

* --gen-td-rule-table output equals the VMIRuleTable.gen.inc row block:
  118/118, one md5 6376d004f5776ea238b1830b3a3cf0bb over 8 runs.
* --gen-td-mem-table output equals the VMIRuleMemTable.gen.inc row block:
  69/69, one md5 c17d4d9dc00e0ec1afed81819ea94b8b over 8 runs.
* tblgen 19.1.7, the build's own llvm-project/build-shared/bin/llvm-tblgen.
  The tree products are unchanged (md5 9501f92ff4c914de2db184ac57efd927 and
  284e86f3289220e6f9e3938e63283c5c).

## Negative checks (not self-certifying)

* Mutating the R_TF_BF16_F32_GS row fails with exit 1, matched=117, and the
  error names that rule; an empty table fails with 118 missing rows.
* Mutating the R_GSLOT_GS memory row fails with exit 1, matched=68.

## Gate numbers

* --check-td-rule-table 118/118; --check-td-mem-table 69/69;
  --check-cpp-rule-table in sync; --check-drift legalRows=45 hand=45 rows=313
  families=28 mismatches=0; --check-candidates candidates=62 ties=0;
  --check-dispatch 13/269; compliance 0/0; unittest 9/9.
* shadow-run 288/288 bound, 95/95 cases, L1=L2=L3=1.0; shadow-rule-emit
  36/36 modules, 103/103 functions; shadow-byte-diff 380/380 identical,
  deterministic.
* llvm-lit test/lit/vmi_new 565 passed / 52 failed; test/lit/vpto 629 passed /
  1 failed; the 53 failure names are identical to the frozen baseline.

## Why a bypass class, and what is still Python

The executable rule table is now TableGen-sourced, but the product emit path
still calls s1_rulebase.cpp_rule_table_text() / cpp_memory_rule_table_text()
(Python), so nothing switches until the next batch.  Promotion of the 86
VMIRuleTableEntry records to VMIEmitRule (adding emit and handRows) is blocked
on the extui/extsi twin model: making them solver-visible today ties every
extui probe with its extsi twin in --check-candidates.

## Remaining

1. Legality rows: 28 families / 313 P2-P5 rows plus the 45 cast rows are still
   _LEGALITY_ROW_DATA / the pinned manifest, not TD records.
2. Generator switch: point --emit-cpp-rule-table at the TD projection, then
   retire the Python S1_RULES / MEMORY_RULES data.
3. 33 stale TD-only VMIEmitRule names remain (no S1 row); retire or reconcile.
4. Gen A promotion: give the 86 bypass records emit/handRows and resolve the
   twin-probe collision.
5. Variant emits: the VA_* axis records carry id and guard; their ordered emit
   plans (fastmath_z_nosat et al.) are not migrated yet.
