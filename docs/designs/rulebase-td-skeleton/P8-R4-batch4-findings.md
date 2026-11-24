<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# P8-R4 batch 4 findings: the solver cost carrier becomes TableGen data

Branch feature/vmi-layout-solver-cost-rework; parent commit e9879e843.

## Landed

* **The intrinsic-cost carrier is now TD data.** `VMICommon.td` declares
  `VMISolverCostRule<ruleId, formula, preferencePenalty>` and
  `VMICastConvertRules.td` states the three `F_GroupSlotWiden` declarations
  (`SC_R_TF_BF16_F32_GS8`, `SC_R_XF_BF16_F32_GS8`, `SC_R_XI_GS8_2_TO_GS8`).
  `sources.load_solver_cost_rules` reads them and
  `gen_solver.cost_declarations_from_td` renders the artifact from them, so the
  carrier no longer depends on the executable rules existing.
* **A migration-safe consistency gate replaces the old self-derivation.**
  `cost_declarations_from_td` fails when a live, solver-visible rule declares a
  non-default `intrinsicCost`/`preferencePenalty` that the carrier does not
  state (or states differently). A carrier entry whose rule has retired is
  valid, which is exactly what the 33-rule retirement needs. `--gen-solver`
  and `--check-drift` read the carrier; `cost_declarations` (rule-derived)
  stays as the cross-check.
* **Tests.** `tests/test_td_cost.py` adds seven cases: the carrier states every
  live cost, the artifact is byte-identical to the tree, the carrier survives
  rule retirement, a missing/wrong/unknown carrier fails, and editing the TD
  `SC_R_TF_BF16_F32_GS8` record to `F_None` changes the rendered artifact (not
  self-certifying). unittest 21 -> 28.

## Byte-identity evidence

Before and after `--gen-solver` (unchanged):

```text
9501f92ff4c914de2db184ac57efd927  lib/PTO/Transforms/VMIToVPTO/VMIRuleTable.gen.inc
284e86f3289220e6f9e3938e63283c5c  lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc
badfac109670038ae76c75a21046296b  lib/PTO/Transforms/VMI/VMIRuleSolver.gen.inc
7451132a38707e3ab3dad328e47831f3  lib/PTO/Transforms/VMI/VMIRuleSolverCosts.gen.inc
```

No file under `lib/`, `include/`, `tools/ptoas/` or `test/` changed, so the lit
and shadow gates are the pre-change baseline by construction (the changed files
are the two `.td` sources, four `tools/vmi-rulegen` Python files, the new test,
the README and the coverage freeze file).

## Gate numbers (tblgen 19.1.7)

```text
--check-td-rule-table   118/118          --check-td-mem-table   69/69
--check-td-legality     313/313 + 45/45  --check-cpp-rule-table in sync
--check-drift           legalRows=45 handLegalRows=45 costRules=3 mismatches=0
--check-candidates      62 candidates / 0 ties / 278 probes
--check-dispatch        13 rules / 269 probes
--hand-rows             phaseMismatches=0 / coverageReady=true
--check-coverage        forwardRows=87 reverseRules=62 phaseMismatches=0
unittest                28/28
compliance              0 errors / 0 warnings (--base HEAD)
```

`tools/vmi-rulegen --tblgen <19.1.7> --gen-solver` rewrites the two products
and 28 legality includes with no byte change. The negative test above proves
the carrier follows the TD record rather than the tree artifact.

## Why the 86-record promotion and the 33-rule retirement are still open

The cost-carrier half of item 2 is done; the rest is blocked on a coherent
finite-class model, and the experiments below pin the exact gap. Promoting the
86 `VMIRuleTableEntry` records into the candidate model currently (defaults
`ruleKind=legal`, `rank=1`, `priority=0`) gives `candidates=148` with
`staticDuplicateKeys=6` and `probeTies=20`, and removing the 33 then drops
coverage (`--check-coverage` reports the `legal:180-194` group-slot rows and the
`fptosi`/`sitofp`/`same-width-cast` rows). Three measured sub-gaps:

1. **`sources._build_rule` ignores `rulePackedClass`.** The executable
   projection reads it; the candidate model takes `shape.packedClass`, so the
   86 shared-`ShCastAny` records all become `Any` and `R_XF_BF16_F32_CC`
   collides with `R_XF_16_32_CC`. Two decouplings were prototyped: (a) reserve
   the fine class for the static key only and keep the coarse class for cell
   expansion, and (b) let both probes and the key use the fine class. (a)
   reaches `staticDuplicateKeys=0`; (b) still leaves `probeTies=0` only if
   `domains.compat` accepts the new classes, which then breaks forward coverage
   because an `Any` row expands over every compatible fine class while the
   rule set does not cover them all.
2. **`sources.canon_layout` drops the deinterleaved lane stride.** `DLS<f,s>`
   collapses to `d(f)`, so the four `*_D2LS2/D2LS4` records collide with the
   unit-stride `D2` records. Re-emitting `dls(f,s)` removes the four static
   collisions, but the pinned atom set (`layout_atoms` from the 30ade73a3 cast
   tables) has no `dls` literal, so the candidate vocabulary must extend too.
3. **The 86 records carry no shape/kind/priority/handRows.** `rule_cells` and
   reverse coverage need them. A `gs*` executable key (the token the
   `--gen-td-rule-table` projection already emits for every group-slot record)
   plus an `expand_layout_atom("gs*")` expansion recovers the `legal:180-194`
   group-slot rows and drops `phaseMismatches` from 28 to 9; the remaining
   failures (`legal:151`, `legal:154-156`, `legal:172`, `legal:174`, and the
   every-record `handRows` reverse rule) are the shape/kind/handRows generation
   that must be filled from the frozen manifest.

Retirement is additionally gated on `probeTies`: with the decoupled key class
the two remaining ties are `R_XF_16_32_GS`/`R_XF_BF16_F32_GS` and
`R_TF_32_16_GS`/`R_TF_BF16_F32_GS`, which differ only by the fine class. A
correct fix makes the probe class follow the fine class while keeping the
coverage class coarse, i.e. one explicit two-level class model, rather than
either half alone. That model change is the single prerequisite for promotion.

## Hard coverage blockers (measured, not a model gap)

Under the current model, **34 of the 87 manifest layout rows are covered only by
TD-only rules**. Most are the group-slot family (`legal:180-201`, plus the
`gs(8)` BF16 rows `high:124/126`, `legal:146/148`, `preferred:66-71`) and are
exactly what the 86 records' group-slot entries would cover once the
`gs*` canonicalisation lands. Two rows have **no executable-rule substitute at
all**:

* `legal:151` (extf `16->16` `c()->c()`) is covered only by
  `R_XF_16_16_C_C`; the executable table has no extf `16->16` row.
* `legal:156` (extf `8->16` `d(2)->d(4)`) is covered only by
  `R_XF_8_16_D2_D4`; the 86 have no extf `8->16` `d(2)->d(4)` entry.

Retiring those two rules is therefore not lossless: it either drops forward
coverage, adds a new executable table row (breaking
`VMIRuleTable.gen.inc` byte-identity), or edits the frozen manifest oracle.
The honest plan is to retire only the rules whose coverage the promoted 86
records fully take over, and keep the no-substitute rules (or a small named
allow-list) until the executable table grows those rows in a product-changing
batch. The three cost declarations did **not** need that treatment: this batch
moved them to the `VMISolverCostRule` carrier first, as required.

## Remaining

1. Add the explicit two-level (key vs coverage) packed-class model, fix
   `_build_rule`, `canon_layout` (`dls`) and `expand_layout_atom` (`gs*` +
   `dls`), then regenerate shape/kind/priority/handRows for the 86 records and
   re-run until `staticDuplicateKeys=0`, `probeTies=0`, `phaseMismatches=0` and
   forward coverage is restored.
2. Retire the TD-only `VMIEmitRule` records whose coverage the promoted 86
   take over; keep the `legal:151` / `legal:156` no-substitute rules (or grow
   the executable table in a product-changing batch). The three cost
   declarations already survive through the `VMISolverCostRule` carrier added
   here. Re-run `--check-candidates`, `--check-coverage`, `--hand-rows`.
3. Add `tableIndex`/`defset` ordering metadata to the cast records so
   `--emit-cpp-rule-table` / `--gen-solver` render in `S1_RULES` order.
4. Switch the generator to TD and delete `S1_RULES` / `MEMORY_RULES` /
   `_LEGALITY_ROW_DATA`; document that the Python side is procedures and tools
   only.
