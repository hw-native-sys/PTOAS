<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# P8-R4 batch 8 findings: executable-table order becomes TableGen data (round 6, item 1)

Branch feature/vmi-layout-solver-cost-rework; parent commit 6b48bef58.

## Landed

* **Every executable row now states its table position in TD.**  `VMIEmitRule`
  and `VMIMemoryRule` gain `string tableSet` (the table the record is an
  executable row of) and `int tableIndex` (its 0-based position).  All 118 cast
  rows and all 69 memory rows are annotated; the 9 TD-only solver records keep
  the defaults (`""` / `-1`).
* **The projection orders rows from the records, not from Python.**
  `td_table.covered_rule_ids()` / `memory_covered_rule_ids()` select the rows
  that declare the table set, sort by `tableIndex`, and fail when the index set
  is not exactly `0..n-1` (a gap or a duplicate is an error, never a silently
  reordered table).  `td_table` no longer imports `S1_RULES` / `MEMORY_RULES`.
* **The field is `tableSet`, not `defset`.**  `defset` is a reserved
  TableGen statement keyword (`TGLexer.cpp`), so it cannot name a field; the
  set discriminator is spelled `tableSet` and documents the constraint in
  `VMICommon.td`.
* **Tests.**  `tests/test_td_table.py` now takes the covered-id lists from the
  records and adds three cases (43 total): the metadata is total over each table,
  swapping two `tableIndex` values reorders the rendered rows (so the order is
  not a def-order coincidence), and a gap/duplicate/re-used index raises.

## Byte-identity evidence

```text
9501f92ff4c914de2db184ac57efd927  lib/PTO/Transforms/VMIToVPTO/VMIRuleTable.gen.inc
284e86f3289220e6f9e3938e63283c5c  lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc
badfac109670038ae76c75a21046296b  lib/PTO/Transforms/VMI/VMIRuleSolver.gen.inc
7451132a38707e3ab3dad328e47831f3  lib/PTO/Transforms/VMI/VMIRuleSolverCosts.gen.inc
```

No file under `lib/`, `include/`, `tools/ptoas/` or `test/` changed.

## Gate numbers (tblgen 19.1.7)

```text
--check-td-rule-table   118/118          --check-td-mem-table   69/69
--check-td-legality     313/313 + 45/45  --check-cpp-rule-table in sync
--check-drift           legalRows=45 handLegalRows=45 costRules=3 mismatches=0
--check-candidates      candidates=127 staticDuplicateKeys=0 probeTies=0 probes=1097
--check-dispatch        13 rules / 269 probes
--hand-rows             phaseMismatches=0 / coverageReady=true
--check-coverage        forwardRows=87 reverseRules=127 phaseMismatches=0
unittest                43/43
```

## Remaining (round 6 items 2-4)

1. Move the op-class / packed-class maps into the TD projection so `td_table`
   no longer imports them from `s1_rulebase`.
2. Switch `--emit-cpp-rule-table` / `--check-cpp-rule-table` / `--gen-solver`
   to the TD projection (still byte-identical), then delete `S1_RULES` /
   `MEMORY_RULES` / `_LEGALITY_ROW_DATA` and document that Python is
   procedures and tools only.
