<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# closure-i: the bitcast width relation moves from guards to named predicates

Replaces the private `VMIGuard` carrier of the bitcast / same-width storage
width relation with the existing named `VMIPredicate` vocabulary, then deletes
the whole parallel mechanism behind it.  The runtime rule table and the emitted
IR are unchanged; only the carrier of one already-evaluated fact moves.

## Phase A: consumer inventory

Case-sensitive grep over `lib/`, `tools/pto-tblgen`, `tools/vmi-rulegen`,
`test/` and `python/`, split into a product consumer (an emitter projects the
field into a `.gen.inc`, or a runtime TU reads the generated value) and a
tool/checker consumer.

| carrier | consumer | class |
|---|---|---|
| generated `VMIRuleTable` `widthRelation` column | `findS1Rule` (`VMIRuleEmitter.cpp:980-989`) | product, **sole reader** |
| `VMIRuleTableEntry.guards` / `VMIEmitRule.guards` | `pto-tblgen` `VMIRuleTableEmitter.cpp::widthRelation()` | product projection |
| " | `sources.py::_build_rule` (`rule["guards"]`) | tool projection |
| " | `emission.py::_extract_cast_rules` (`declared["guards"]`) | tool ledger |
| " | `domains.py::rule_width_set` (`checks.py` `--check-candidates`, `rule_cells`, `rule_matches_probe`) | tool coverage |
| " | `probes.py::NEUTRAL_FIELD_VALUES` | tool probe |
| " | `test_checks.py`, `test_two_level_class.py`, `test_probes.py` | test |

The **generated column had exactly one reader**, `findS1Rule`; no checker
parses it.  The `guards` field has tool-side readers, which is exactly the
case the migration plan's item 4 covers: they now read the predicate list or
derive the relation from the rule's explicit width pair.

## Deleted mechanisms and concepts (12)

1. `class VMIGuard` (`VMICommon.td`)
2. `def G_SameWidth`
3. `def G_WidthChanging`
4. `def G_NoMergePmode` (never referenced anywhere)
5. `VMIRuleTableEntry.guards` field
6. `VMIEmitRule.guards` field
7. `widthRelation()` record projection (`VMIRuleTableEmitter.cpp`)
8. the rendered `widthRelation` table column
9. `VMIRuleDecl.widthRelation` field
10. the `findS1Rule` widthRelation special case
11. the `sources.py` guards projection (`rule["guards"]`)
12. the `emission.py` `declared["guards"]` ledger projection

Added: `P_SameWidth` / `P_WidthChanging` (`evalPredSameWidth` /
`evalPredWidthChanging`), and one documented runtime invariant: a rule whose
record declares no explicit `(srcBits, dstBits)` pair is relation-only, and its
width gate is the width predicate `allPredicatesHold` has already evaluated.

## Behavior preservation

- The three rules change only their carrier: `R_BC_EQWIDTH` and
  `R_SWC_IDENTITY` carry `P_SameWidth`, `R_BC_WIDENING_C` carries
  `P_WidthChanging`; the signedness / layout / packed / rank keys are
  untouched, so rule id and variantId are unchanged.
- `--check-candidates` reproduces `144/0/1063/0` (its `rule_width_set` now
  expands the same widths from the predicate list), and form-A
  `208/61/147` + `311/80/231` are unchanged.

## Ledger delta

| artifact | before md5 | after md5 | entries |
|---|---|---|---|
| `emission-inventory.json` | `eb51d8247ae4318af71017275ca2630f` | `7c6b7aab2dd93008d8c7973d985cfea1` | 213 rules; counts unchanged (gaps 88, unresolved 0) |
| `inventory-gaps.json` | `802158decccb1f7ecd5deda1c6bbf4fb` | `814e2c540f244b3aa2057015d7b937c7` | 88 GAP-TEST (pre-existing) |
| `evidence-classification.json` | `1b5b182670664986de1626bb10d15b87` | `fec9221f08cdacbd3ff8ed4e173ebad2` | 4902 -> 4758 items; gap 3141 -> 2997 (-144), detail 1450, requirement 311 |
| `design-gaps.json` | `7384308c0178461d3760d573618b933b` | `9e70cdf5643a01c425912f5832e36283` | 3142 -> 2998 (-144 FIELD items) |
| `requirements.json` | `b108ddf4720058e78160d27aefc65edb` | `2d5eb3584356aafbdce3b137812de58a` | 311 (id renumber only) |
| `isolation-register.json` | `dce51a25e9d4b325fb4d633ef1cd6d29` | `66654d0cbd0ae2e024df117eebe1d79e` | 1454 (id renumber only) |
| `form-a-declarations.json` | `99bf6a3d7df8aac1383f6e9fc2dbd6a6` | `32b8b6bffa45b26b1a45d12849a94df0` | 61; echoed cell loses `guards` |
| `form-a-scan.json` | `6291c954251ccdbc45f2c4b06fe37838` | `664a3d5bcf31b3590df948839279fa7b` | counts unchanged; REQ ids renumber |
| `form-a-emitfunc-proposals.json` | `144d58e919fab2e1a1397019b089e2e0` | unchanged | 0 |
| `decisions.json` | `76e2531426b4cbeb7f09e3ad9b940040` | unchanged | 19 |

The classification count falls from `4763/4763` to `4619/4619`: exactly one
`FIELD:<rule>.guards` item per cast rule disappears.

## Generated products

Only two of the 34 `.gen.inc` products change; the other 32 are byte-identical.

* `VMIPredicateTable.gen.inc` `378e05023399c666eb850533974fa235` ->
  `7cc8d92b477743a28180993a7bef545b`: two new enum entries
  (`P_SameWidth = 5`, `P_WidthChanging = 8`), `P_SatActive` 5->6 and
  `P_SatNosat` 6->7, `kNumPredicates` 7->9, and the two evaluator rows.
* `VMIRuleTable.gen.inc` `6177a0532c6096f81ef3d7c3d231ef0b` ->
  `4743cfc6e4faa0d1b5c56bcf698b57fc`: all 139 executable rows lose the
  `"<relation>"` column; in addition `R_BC_EQWIDTH` gains `0x20`
  (`P_SameWidth`), `R_BC_WIDENING_C` gains `0x100` (`P_WidthChanging`),
  and the two saturation rules renumber (`0x20->0x40`, `0x40->0x80`).  The
  other 135 rows differ only by the removed column.

## Verification

* `ninja ptoas-vmi-rule-tables`: green, 34/34; anchor `.gen.inc` md5 list above.
* `ninja tools/ptoas/all pto-test-opt`: green (the emitter `.cpp` compiles).
* `--check-candidates 144/0/1063/0`; `--check-predicates 9/9/0/0`;
  `--check-td-legality 313/313 + 45/45`; `--check-classification 4619/4619`;
  `--check-registries` green; `--check-declared-emitted 61/61/61`,
  `approvedEmitFuncs []`; `--check-emitfunc-approval` empty.
* `--check-inventory` keeps its single pre-existing `88 GAP-TEST` red.
* `python3 -m unittest discover -s tools/vmi-rulegen/tests`: 204 tests, 0
  failures with `VMI_RULEGEN_TBLGEN` pinned to LLVM 19.1.7.
* `llvm-lit -sv <build>/test/lit`: 53 failures, the same name set as
  `/tmp/base_fails.txt`.

## Commits

1. `vmi(rules): carry the bitcast width relation as named predicates`
2. `docs(vmi-rulebase): record the guards-to-predicates migration`

## Remaining / next

The design doc §2 still describes the superseded `VMIGuard` / `guards` schema
inside its historical body; the closure-i note at the top marks the current
state.  No other width-relation consumer remains.
