<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# P8-R4 batch 7 findings: lossless retirement of 24 TD-only rules (round 5, item 3)

Branch feature/vmi-layout-solver-cost-rework; parent commit 84dab990d.

## Landed

* **24 TD-only `VMIEmitRule` records are deleted.**  They were the solver-only
  rows with no `S1_RULES` executable row; the 86 promoted rows plus the 32 rich
  rows now cover every manifest cell and phase they carried.
* **The 9 records that cannot be losslessly retired stay in a named
  allow-list**, documented in the `VMICastConvertRules.td` header and listed
  here with the measured reason:

  | record | anchor | why it must stay |
  |---|---|---|
  | `R_FPI_SAMEWIDTH` | `P6:1262-1288` (P1) | the fptosi/fptoui same-width identity; no executable row supplies the P1 anchor |
  | `R_FPI_WIDEN_DENSE` | `P6:1540-1564` (P2) | fptosi 16->32 same-layout anchor, still needed after the executable LS2_C/C_D2 rows |
  | `R_FPI_WIDEN_FACTOR` | `legal:154` | fptosi/fptoui 8->16 cells legal:154 needs; the executable table has no fptosi 8->16 row |
  | `R_FPI_NARROW_4X` | `legal:174` | fptosi/fptoui 32->8 cells legal:174 needs; no executable fptosi 32->8 row |
  | `R_SWC_IDENTITY` | `SolverQueries.inc:183` | the same-width-cast identity anchor |
  | `R_XF_16_16_C_C` | `legal:151` | extf 16->16 c()->c(): **no executable substitute at all** |
  | `R_XF_8_16_D2_D4` | `legal:156` | extf 8->16 d(2)->d(4): **no executable substitute at all** |
  | `R_XF_8_16_LS2_C_ANY` | `legal:155` | the any-chunk extf 8->16 ls(2)->c() cells the chunk-1 row does not cover |
  | `R_XF_8_32_LS4_C_ANY` | `legal:172` | the any-chunk extf 8->32 ls(4)->c() cells the chunk-1 row does not cover |

  Evidence: removing any one of the nine makes `--check-coverage` fail with
  `forwardRows < 87` (partial cells for `legal:154/155/172/174`, `0/N` for
  `legal:151/156`) or `--hand-rows`/`--check-coverage` report a phase mismatch
  (`P6:1262-1288` stored P1 -> derived P2, the `SolverQueries.inc:183` / `P6`
  anchors -> `derived None`).  Each of the other 24 is individually green on
  removal and all 24 together stay green (measured with the promotion applied).

## Gate numbers after retirement (tblgen 19.1.7)

```text
--check-candidates      candidates=127 staticDuplicateKeys=0 probeTies=0 probes=1097
--check-coverage        forwardRows=87 reverseRules=127 phaseMismatches=0
--hand-rows             phaseMismatches=0 / coverageReady=true
--check-td-rule-table   118/118          --check-td-mem-table   69/69
--check-td-legality     313/313 + 45/45  --check-cpp-rule-table in sync
--check-drift           legalRows=45 handLegalRows=45 costRules=3 mismatches=0
--check-dispatch        13 rules / 269 probes
--shadow-run            288/288 bound, 288/288 emittable, 95/95 cases, L1=L2=L3=1.0
unittest                40/40
compliance              0 errors / 0 warnings (--base HEAD)
```

The three `VMISolverCostRule` declarations still price the retired
`R_TF_BF16_F32_GS8` / `R_XF_BF16_F32_GS8` / `R_XI_GS8_2_TO_GS8`, so the cost
artifact survives its rules exactly as batch 4 designed; `--check-drift` reads
the carrier and stays green.  `test_td_cost` now exercises the live-rule
consistency gate with a synthetic priced rule instead of the retired rows.

## Byte-identity evidence

```text
9501f92ff4c914de2db184ac57efd927  lib/PTO/Transforms/VMIToVPTO/VMIRuleTable.gen.inc
284e86f3289220e6f9e3938e63283c5c  lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc
badfac109670038ae76c75a21046296b  lib/PTO/Transforms/VMI/VMIRuleSolver.gen.inc
7451132a38707e3ab3dad328e47831f3  lib/PTO/Transforms/VMI/VMIRuleSolverCosts.gen.inc
```

## Remaining (round 5 items 4-5)

1. Add `tableIndex`/`defset` ordering metadata to the cast and memory records so
   the generator can order the rows from TD alone.
2. Switch `--emit-cpp-rule-table`/`--gen-solver` to the TD projection (the
   `td_table.render_rows` output is already byte-identical in `S1_RULES` order)
   and delete `S1_RULES` / `MEMORY_RULES` / `_LEGALITY_ROW_DATA`; document that
   Python is procedures and tools only.
