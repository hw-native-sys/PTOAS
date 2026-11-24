<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# P8-R4 batch 6 findings: the 86 executable rows become first-class emit rules (round 5, item 2)

Branch feature/vmi-layout-solver-cost-rework; parent commit cc4e1d6be.

## Landed

* **All 86 `VMIRuleTableEntry` records are promoted to `VMIEmitRule`.**  Each
  record now states `let phase = "P2";` and one `let handRows = [...];`
  provenance anchor; every other solver field keeps the `VMIEmitRule` default
  (`ruleKind = "legal"`, `rank = 1`, `priority = 0`, `solverVisible = 1`).  No
  `VMIRuleTableEntry` record remains, so `sources.load_rules` now reads the full
  118-row executable table (32 rich rows + 86 promoted) instead of 65.
* **Group-slot layouts are the executable `gs*` wildcard.**
  `sources._canon_anonymous` returns `gs*` for every `group_slots` pattern and
  `domains.expand_layout_atom("gs*")` expands it over the pinned `gs(...)`
  anchors, so one record keys the whole family the way the C++ projection does.
* **handRows derivation.**  Each promoted rule is matched to the frozen manifest
  by (op in the table provenance, width intersection, layout with `gs*` as any
  gs anchor and `dls(f,s)` normalised to `d(f)`, `typeClass` compatibility),
  tightest tier first: 60 direct layout/anchor rows, 19 type-class-compatible
  family rows (the `D`/`LS`/`DLS` physical splits of a canonical row), and 7
  loose fallbacks.  `R_FS_16_16_SAME` takes the same-width layout-fact anchor
  `SolverQueries.inc:183` its S1 comment names.  Forward coverage never depends
  on `handRows`, so the choice only fixes reverse coverage.

## Gate numbers (tblgen 19.1.7)

```text
--check-candidates      candidates=148 staticDuplicateKeys=0 probeTies=0 probes=1293
--check-coverage        forwardRows=87 reverseRules=148 phaseMismatches=0
--hand-rows             phaseMismatches=0 / coverageReady=true
--check-td-rule-table   118/118          --check-td-mem-table   69/69
--check-td-legality     313/313 + 45/45  --check-cpp-rule-table in sync
--check-drift           legalRows=45 handLegalRows=45 costRules=3 mismatches=0
--check-dispatch        13 rules / 269 probes
--shadow-run            288/288 bound, 288/288 emittable, 95/95 cases, L1=L2=L3=1.0
unittest                40/40
compliance              0 errors / 0 warnings (--base HEAD)
```

The pre-promotion failures the batch-4 note measured
(`candidates=148` with `staticDuplicateKeys=6`, `probeTies=20`,
`phaseMismatches=28`) are gone: the two-level packed-class key of batch 5 plus
`gs*`/`dls` layout atoms remove every static collision and probe tie while the
coarse coverage class keeps the `Any` legend row usable.  No product changed.

## Byte-identity evidence

```text
9501f92ff4c914de2db184ac57efd927  lib/PTO/Transforms/VMIToVPTO/VMIRuleTable.gen.inc
284e86f3289220e6f9e3938e63283c5c  lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc
badfac109670038ae76c75a21046296b  lib/PTO/Transforms/VMI/VMIRuleSolver.gen.inc
7451132a38707e3ab3dad328e47831f3  lib/PTO/Transforms/VMI/VMIRuleSolverCosts.gen.inc
```

## Remaining (round 5 items 3-5)

1. Retire the 24 TD-only `VMIEmitRule` records whose coverage the promoted rows
   take over.  The 9 that must stay are `R_FPI_NARROW_4X` (legal:174),
   `R_FPI_SAMEWIDTH` (P6:1262-1288, P1), `R_FPI_WIDEN_DENSE` (P6:1540-1564),
   `R_FPI_WIDEN_FACTOR` (legal:154), `R_SWC_IDENTITY` (SolverQueries.inc:183),
   `R_XF_16_16_C_C` (legal:151), `R_XF_8_16_D2_D4` (legal:156),
   `R_XF_8_16_LS2_C_ANY` (legal:155) and `R_XF_8_32_LS4_C_ANY` (legal:172);
   the first four/`R_SWC_IDENTITY` cover the fptosi/sitofp/same-width families
   the executable table does not spell, the last four are the partial or
   no-substitute rows the batch-4 note named.
2. Add `tableIndex`/`defset` ordering metadata for the generator switch.
3. Switch `--emit-cpp-rule-table`/`--gen-solver` to TD and delete `S1_RULES` /
   `MEMORY_RULES` / `_LEGALITY_ROW_DATA`.
