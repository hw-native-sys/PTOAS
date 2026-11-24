<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# P8-R4 batch 3 findings: Gen A reads the explicit TD cast rows; twin dedup

Branch `feature/vmi-layout-solver-cost-rework`; parent commit a469ae986.
Landed as 1261972e9 (Gen A cast body) and 088a0c50f (twin dedup).

## Landed

* **Gen A cast body from the explicit TD rows.** `gen_solver.load_cast_legal_rows`
  projects the 45 `kLegalCastLayoutPatterns` `VMILegalityRow` records through
  the shared `CAST_LEGAL_SPEC` parser.  `build_legal_rows` and the whole
  `_Claim` derivation were deleted; `--gen-solver` and `--check-drift` now read
  the legality records.  The one lossy point was spelling: the parser
  canonicalises `gs(8,2)` to `gs(8, 2)`, while the executable artifact is
  compact.  `_compact_layout` re-renders every layout token without the
  separator space, so the body is byte-identical.
* **Signedness-twin dedup.** `_ranked_matches` now drops a twin match
  (`OpExpansion`: extsi/extui, fptosi/fptoui) that would tie with a literal-op
  match at the same (rank, priority).  Inert on today's 65 rules; under a
  simulated promotion it removes every twin tie.

## Byte-identity evidence

Product artifacts after `--gen-solver` (identical before and after the switch):

```text
9501f92ff4c914de2db184ac57efd927  lib/PTO/Transforms/VMIToVPTO/VMIRuleTable.gen.inc
284e86f3289220e6f9e3938e63283c5c  lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc
badfac109670038ae76c75a21046296b  lib/PTO/Transforms/VMI/VMIRuleSolver.gen.inc
7451132a38707e3ab3dad328e47831f3  lib/PTO/Transforms/VMI/VMIRuleSolverCosts.gen.inc
```

No file under `lib/`, `include/`, `tools/ptoas/` or `test/` changed, so the
lit and shadow gates are the pre-change baseline by construction.

## Gate numbers (tblgen 19.1.7)

```text
--check-td-rule-table   118/118        --check-td-mem-table   69/69
--check-td-legality     313/313 + 45/45 --check-cpp-rule-table in sync
--check-drift           legalRows=45 handLegalRows=45 costRules=3 mismatches=0
--check-candidates      62 candidates / 0 ties / 278 probes
--check-dispatch        13 rules / 269 probes
--hand-rows             phaseMismatches=0
--check-coverage        forwardRows=87 reverseRules=62 phaseMismatches=0
unittest                21/21  (was 17/17; +4 new TD-row/twin tests)
compliance              0 errors / 0 warnings
```

Not self-certifying (fresh evidence this batch): mutating a TD cast row's type
class makes `--check-drift` exit 1 (`regenerated 4155 vs checked-in 4159` plus
`row 0: generated ...Any... != manifest ...BF16F32...`); dropping the last cast
record exits 1 with `legalRows=44 handLegalRows=45`.

## Why the 33 stale VMIEmitRule are not retired yet

The Gen A precondition is now met, but retirement still regresses two green
gates, so it was not forced.  Measured on a scratch TD with the 33 removed
(`--td /tmp/td_no33`):

```text
--check-candidates    candidates 62 -> 32, ties 0   (coverage of the candidate gate drops)
--hand-rows           phaseMismatches 0 -> 45       ("P6:1540-1564: P2 != P1", ...)
--check-coverage      forward 87 rows -> 50 errors   ("legal:146: forward coverage 0/27",
                                                       "high:124: forward coverage 0/3", ...)
```

The 33 are also the sole carrier of the three cost declarations
(`R_TF_BF16_F32_GS8`, `R_XF_BF16_F32_GS8`, `R_XI_GS8_2_TO_GS8`, all
`F_GroupSlotWiden`), so deleting them empties `VMIRuleSolverCosts.gen.inc`.
Retirement therefore has to land together with the 86-record promotion (which
restores coverage) and a cost carrier that survives the rule deletion.  The
honest options are: (a) promote the 86 first, then retire the 33 in the same
commit that re-sources `--check-coverage`; or (b) keep the 3 cost rules and
retire only the 30 non-cost names.  This round chose (a)'s prerequisite, not a
forced partial delete.

## What blocks the 86-record promotion (item 3)

Promoting the 86 `VMIRuleTableEntry` records to `VMIEmitRule` needs more than
`emit`/`handRows`; a simulated promotion (defaults `ruleKind=legal`,
`rank=1`, `priority=0`) gives:

```text
candidates 148, probes 356, staticDuplicateKeys 6, probeTies 20
after the twin dedup:                        probeTies 6
```

Three concrete data-model gaps remain:

1. **`sources._build_rule` ignores `rulePackedClass`.**  It takes the packed
   class from `shape.packedClass` only, so every promoted record whose shape is
   the shared `ShCastAny` becomes `Any`.  The executable projection
   (`td_table.packed_class`) already reads the override; the candidate model
   must too, or `R_XF_BF16_F32_*` and `R_XF_16_32_*` collide.
2. **`sources.canon_layout` drops `laneStride` for `deinterleaved`.**  `DLS<f,s>`
   canonicalises to `d(f)`, so `R_TF_32_16_D2_D2LS2` and `R_TF_BF16_F32_D2_D2`
   share one cover key.  The candidate vocabulary (`Lambda`) has no `dls`
   token, so fixing this also extends the freeze/atom set.
3. **The 86 records carry no shape, kind, priority or handRows.**  Their
   `shape` is the class default `ShCastAny`; `handRows` is empty, `ruleKind`
   and `priority` are absent.  These have to be generated from
   `S1_RULES` + the frozen manifest (the reverse of `--gen-td-rule-table`)
   before coverage and the candidate gate can be re-based on TD alone.

The static collisions are the same lane-stride gap: `d(2)`/`d(4)` keys shared
by `R_TF_32_16_D2_D2LS2`, `R_TF_BF16_F32_D2LS2_D2LS2`,
`R_TF_BF16_F32_D2LS4_D2LS4`, `R_TF_BF16_F32_D2_D2`.

## Remaining

1. Generate shape/kind/priority/handRows for the 86 records and fix the two
   `sources.py` projections above; re-run the promotion simulation until
   `staticDuplicateKeys=0` and `probeTies=0`.
2. Retire the 33 (or their 30 non-cost names) and add a TD carrier for the three
   `F_GroupSlotWiden` declarations, keeping
   `VMIRuleSolverCosts.gen.inc` byte-identical.
3. Point `--emit-cpp-rule-table` / `--gen-td-rule-table` order at the TD
   records (memory order is already 69/69; cast needs `tableIndex`/`defset`),
   then delete `S1_RULES` / `MEMORY_RULES` / `_LEGALITY_ROW_DATA`.
4. Re-freeze `coverage/td-rule-source.freeze.json` only when the TD inputs
   change; this round changed no `.td` file, so the 19.1.7 freeze is untouched.
