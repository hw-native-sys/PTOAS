<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# closure-h: tool-only Layer-2 field removal

Removes every Layer-2 carrier whose only consumers are the rulegen checks and the
process ledger, and the gates/ledger items that read them.  The user policy is:
**a field with no product consumer that only the tools/checkers use is deleted**,
and the dependent checks and ledger entries may go with it.

## Method

For each candidate field, case-sensitive grep over `lib/`, `tools/pto-tblgen`,
`tools/vmi-rulegen` and `test/`/`tests/`/`python/`, separated into:

* a **product consumer**: a `pto-tblgen` emitter reads the field (so it lands in
  a `.gen.inc` product) or a runtime translation unit reads the generated value;
* a **tool/checker consumer**: only `vmi_rulegen` / tests read it.

The two TB emitter projections are the authority for "product consumer":
`VMIRuleTableEmitter.cpp`, `VMIRuleMemTableEmitter.cpp`,
`VMIRuleSolverCostsEmitter.cpp`, `VMIRuleEmitStepsEmitter.cpp`,
`VMIRuleLegalityEmitter.cpp`.

## Three-class inventory

**(1) no consumer at all** — deleted with the schema:

| carrier | evidence |
|---|---|
| `VMIRuleTableEntry.bf16PairGuard` / `VMIEmitRule.bf16PairGuard` | no `let` assignment; only a prose comment in `VMIRuleEmitter.cpp:1452` |
| `VMIVariantAxis.guard` | the emitter tests only `variants` non-empty; the runtime re-evaluates the named `VMIPredicate` |
| `VMIMemoryRule.guard` | not projected; the matcher fact lives in `VMIRuleEmitter.cpp` |
| `VMIEmitRule.prohibitions` + `VMIProhibition` + the 4 `P_*` probes | 0 assignments; the only reader was the dead illegal-rule branch of `checks._assert_widths` |

**(2) tool/checker/ledger-only** — deleted, gates and ledger items removed:

| field | consumers removed |
|---|---|
| `emit` | `emission.py` declared carrier + `emit` gap, `probes.py`/\`process_gates.py` workaround class, `spike.py` declared-cost |
| `emitCount` | same workaround class |
| `evidence` | `emission.py` declared carrier, process classification (provenance) |
| `handRows` | `--hand-rows` / `--check-coverage` reverse map, freeze, classification |
| `phase` | `--check-coverage` phase derivation, freeze, classification |
| `ruleKind` | candidate/solver filters, `rank == RankOf(ruleKind)`, `VMIRankOf` + `RankOf_*` |
| `solverVisible` | candidate/solver-visible filters |

**(3) kept** — product consumer:

| field | consumer |
|---|---|
| `op / priority / executable / rank / rulePackedClass / srcBits / dstBits / srcLayout / dstLayout / guards / variants / groupSlotBf16Variant / predicates / srcView / dstView / emitExpr` | `VMIRuleTableEmitter.cpp` / `VMIRuleEmitStepsEmitter.cpp` (order, match key, predicate mask, width relation, generated emit steps) |
| `VMIMemoryRule.op / resultLayout / procedure / variant` | `VMIRuleMemTableEmitter.cpp` |
| `intrinsicCost / preferencePenalty` | `VMIRuleSolverCostsEmitter.cpp` (via `VMISolverCostRule.formula / preferencePenalty`); the runtime layout solver reads the generated penalties |
| `VMILegalityRow.family / index / fields` | `VMIRuleLegalityEmitter.cpp` |
| `VMIPredicate.fn`, `VMISignednessView.view`, `VMIPackedClass.cls`, layout `kind/factor/laneStride` | table projection |

`guards` (the `list<VMIGuard>`) stays because `widthRelation()` projects
`G_SameWidth` / `G_WidthChanging` into the row's width relation; `VMIEmitStep`
and `VMICostAttr` stay as the (now only form-A-adjacent) step vocabulary.

## Deleted edits

* `VMICommon.td`: 9 `VMIEmitRule` field declarations, 2 `VMIRuleTableEntry` /
  `VMIVariantAxis` / `VMIMemoryRule` declarations, the `VMIProhibition` and
  `VMIRankOf` classes and the 4 `RankOf_*` defs.
* `VMICastConvertRules.td`: 398 `let` assignments (emit 42, emitCount 22,
  evidence 42, handRows 144, phase 144, ruleKind 4) and the 4 `P_*` probe defs.
* `VMIMemoryRules.td`: 15 `let guard = ...` assignments.
* `tools/vmi-rulegen`: `manifest.py`, `oracle.py`, `schema.py`,
  `data/coverage/hand-rows.schema.json`, `tests/test_manifests.py` deleted; the
  readers rewritten in `sources.py`, `checks.py`, `domains.py`, `emission.py`,
  `process_gates.py`, `probes.py`, `spike.py`, `gen_solver.py`, `cli.py`.

## Removed gates

* `--freeze-hand-rows`, `--hand-rows`, `--check-coverage`, `--schema-version`,
  `--oracle` CLI subcommands.
* The `hand-rows.schema.json` draft-07 validation (built-in mirror + `jsonschema`)
  and the `oracle/`-linked freeze path.
* `--check-candidates` keeps its `144/0/1063/0` metrics (all `VMIEmitRule`
  records are candidates now) but loses the `rank == RankOf(ruleKind)` and
  illegal-prohibition assertions.

## Ledger delta

| artifact | before md5 | after md5 | entries before -> after |
|---|---|---|---|
| `emission-inventory.json` | `023167750abf744d4b7f5c1d8bf6e2bd` | `eb51d8247ae4318af71017275ca2630f` | 213 rules; unresolved 103 -> 0 |
| `inventory-gaps.json` | `df1673e67d6786252495a120c74e21cf` | `802158decccb1f7ecd5deda1c6bbf4fb` | gaps 88, unresolved 103 -> 0 |
| `evidence-classification.json` | `aaebbbc3d9df43faabd03635e2d29f01` | `1b5b182670664986de1626bb10d15b87` | 6267 -> 4902 items; detail 2239 -> 1450, workaround 576 -> 0, gap 3141, requirement 311 |
| `requirements.json` | `7dfe9a2c454f9a57c4ea27ae26f4e329` | `b108ddf4720058e78160d27aefc65edb` | 311 -> 311 |
| `isolation-register.json` | `ff55992e5f63a74e1b8bc2fbe6d57ec6` | `dce51a25e9d4b325fb4d633ef1cd6d29` | 2819 -> 1454 |
| `design-gaps.json` | `7c7bff2b4e2ac7d79605c545e00758da` | `7384308c0178461d3760d573618b933b` | 3142 -> 3142 |
| `form-a-declarations.json` | `e2e9ad48239c52a4256a72053765995b` | `99bf6a3d7df8aac1383f6e9fc2dbd6a6` | 61 declarations; only their echoed `cell` lost the deleted keys |
| `form-a-scan.json` | `43e5f5021b3a196456c18a70c33381f9` | `6291c954251ccdbc45f2c4b06fe37838` | counts unchanged (208/61/147, 311/80/231) |
| `form-a-emitfunc-proposals.json` | `144d58e919fab2e1a1397019b089e2e0` | unchanged | 0 proposals |
| `coverage/hand-rows.pinned.json` | `465e1b2b95146f2be566b5dde0894c14` | unchanged | kept as the cast-legality oracle |
| `decisions.json` | `c0e5a54ef657f8b4433f68acee3968d1` | DEC-19 added, revision 10 -> 11 | 18 -> 19 decisions |

The `--check-inventory` red set shrinks from
`{103 no-emit, 88 GAP-TEST, 103 unresolved}` to `{88 GAP-TEST}`; GAP-TEST is
pre-existing (also red at the baseline) and is recorded by DEC-18.

## Generated products

All **34** `.gen.inc` products are byte-identical before and after
(`md5sum` list unchanged), because none of the deleted carriers is projected.
Anchor examples: `VMIRuleTable.gen.inc 6177a0532c6096f81ef3d7c3d231ef0b`,
`VMIRuleMemTable.gen.inc f341202a2409759f863df1781b109c93`,
`VMIRuleSolverCosts.gen.inc 3c4b992d241345a85c294f8c83b366c1`,
`VMIEmitSteps.gen.inc a24a5c24321bc555d9102e1bdb28ec93`.

## Verification

* `ninja ptoas-vmi-rule-tables`: green; 34/34 products byte-identical.
* `--check-candidates` `144/0/1063/0`; `--check-predicates` `7/7/0/0`;
  `--check-td-legality` `313/313` + `45/45`.
* `--scan-form-a` unchanged: rules 208/61/147, requirements 311/80/231.
* `--check-declared-emitted` `61/61/61`, `approvedEmitFuncs []`;
  `--check-emitfunc-approval` empty.
* `--check-classification` `4763/4763` (was `6128/6128`; delta = -1365 FIELD
  items = 9 cast fields x 144 + 1 memory guard x 69).
* `python3 -m unittest discover -s tools/vmi-rulegen/tests`: 204 tests, 0
  failures with `VMI_RULEGEN_TBLGEN` pinned to LLVM 19.1.7; the 2
  `sourceAnchor` failures without the pin are the pre-existing
  llvm-tblgen-18/`!locs` environment artifact.  `test_manifests.py` (10 tests)
  was deleted with the freeze gate.
* `llvm-lit -sv <build>/test/lit`: 2016 tests, 1962 passed, 53 failed, and the
  53-name set is identical to `/tmp/base_fails.txt`.
* `check_changed_code.py --base 57b48b9f5`: 0 errors, 0 warnings.

## Commits

1. `vmi(rules): drop the tool-only Layer-2 fields and their gates`
2. `docs(vmi-rulebase): record the tool-only field removal`

## Remaining / next

The runtime layout solver still reads its generated penalty table, so
`intrinsicCost` / `preferencePenalty` stay.  The `VMIGuard.expr` /
`VMIGuard.reason` sub-fields and the unused `G_NoMergePmode` def are dead
prose on a class that is still referenced by the projected `guards` list; they
were left in place to keep this change to the named carriers.
`--check-inventory` keeps its single pre-existing GAP-TEST red (88), recorded
by DEC-18.
