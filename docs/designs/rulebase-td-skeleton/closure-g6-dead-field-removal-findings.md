<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# closure-g6: zero-consumer field removal

G6 disposes of the Layer-2 field scan of
`closure-f-zero-consumer-field-scan.md`.  It removes the eight
`VMIEmitRule` fields that scan recorded with no projection, no runtime
accessor and no checker read.  It does **not** touch the four checker-only
fields or the other reserved checker fields; those need the G4 named-plan
registry first.

## Method

Case-sensitive `grep` for each field across `lib/`, `tools/ptoas/`,
`tools/pto-tblgen/`, `tools/vmi-rulegen/vmi_rulegen/`, `test/` and
`tests/`, plus `projection_fields()` (which extracts every
`getValueAs*("field")` from the two pto-tblgen table emitters).  A field is
"dead" only when both give nothing.  Ledger and design-doc hits are derived
or historical, not consumers.

## Deleted (declaration + every assignment)

| field | records | evidence before removal |
|---|---|---|
| `absorbsLayout` | 127 | declaration only (`VMICommon.td`) |
| `alternativeOf` | 127 | declaration only |
| `consumerContract` | 127 | declaration + one `let` on `R_TF_32_16_C_LS2` |
| `directKind` | 127 | declaration only |
| `odContractNote` | 127 | declaration only |
| `physicalDstLayout` | 127 | declaration only |
| `rejectReason` | 127 | declaration only (no `let` anywhere) |
| `sameLayoutRole` | 127 | declaration + three `let`s on `R_FPI_SAMEWIDTH`, `R_BC_EQWIDTH`, `R_SWC_IDENTITY` |

No emitter reads any of them, no `VMIToVPTO` / `ptoas` source reads them,
and no test reads them.  `rejectReason` had no assignment, so no prose is
lost; the other four assigned spellings are not read anywhere.

## Kept this round (real consumer or reserved)

| field | consumer evidence | reason retained |
|---|---|---|
| `emit` | `emission.py:200,938,1125`, `spike.py:174` | declared-sequence carrier; `--check-inventory` requires it for executable rules; deletion is the G4/M0 plan move |
| `emitCount` | `emission.py:201`, `process_gates.py:58` | plan step-count carrier (G4) |
| `handRows` | `manifest.py:72,83,97,100,261`, `checks.py:285-289` | drives `--check-coverage` and the frozen hand-rows manifest |
| `evidence` | `emission.py:207` | spec 1.3 downgrades it to plan-level provenance (G4) |
| `phase` | `emission.py`, `manifest.py:83` | derived phase bookkeeping for `--check-coverage` |
| `intrinsicCost` | `gen_solver.py:182,188,218`, `VMIRuleSolverCostsEmitter.cpp:63` | solver cost carrier input |
| `preferencePenalty` | `VMILayoutConflictSolver.cpp:205,454,1069`, `VMILayoutPlanner.cpp:79,1349,1842` | consumed by the layout solver at runtime |
| `prohibitions` | `checks.py:115-124`, `emission.py:205`, `sources.py:469` | negative-rule probes |
| `ruleKind` | `checks.py:115-117`, `domains.py:163` | `rank == RankOf(ruleKind)` assertion |
| `solverVisible` | `checks.py:134,162,282`, `gen_solver.py:180` | solver visibility filter |
| `VMIMemoryRule.guard` | declared matcher contract; not projected | explicitly reserved by this batch; the memory-dispatch guard is a separate decision |

"Reserved" means the task scoped them out; several are real product consumers
(`preferencePenalty`, `intrinsicCost`) or load-bearing checker inputs
(`emit`, `handRows`), and deleting them without their G4 replacement would
break a green check.

## Generated products

The 32 `.gen.inc` products are **byte-identical** before and after the
removal (md5 list unchanged), because none of the eight fields is projected.
Anchor examples: `VMIRuleTable.gen.inc b72702129fc5dd829cef3e8917d84ae4`,
`VMIRuleMemTable.gen.inc f341202a2409759f863df1781b109c93`,
`VMIRuleSolver.gen.inc e3558d293a56568edb18bd30579c6ed3`,
`VMIRuleSolverCosts.gen.inc 3c4b992d241345a85c294f8c83b366c1`.

## Process-data delta

| artifact | before | after |
|---|---|---|
| `emission-inventory.json` | `93a57ad36765395f86df3c445977e566` | `b6b164c6bd797e8b9ab671c25192952a` |
| `inventory-gaps.json` | `c7f31d7181a3f4c18ab5575908811a5f` | `53190d4918c33250a0852e6f741fdcaf` |
| `evidence-classification.json` | `958f5bde0d7a84fc3ba09d9f575e92f9` | `9e84508de9077d95e2ea35c4de9918ab` |
| `isolation-register.json` | `1802ad7e25254db7a0ceebaa6f1c04ec` | `93ddfd6a8bc5fcf08241edc27e47aa52` |
| `requirements.json` | `70b31eefbfc5f2c9d79863ed1f82101b` | `032ad6ed9f85ed1ea3a66a9ea8931edb` |
| `design-gaps.json` | `057fb99173dcf223fa46e77fe48a86f3` | `ddd826ea777d3917a2194e9349cbae8c` |
| `decisions.json` | `9eb505c76e2bf53e90de69b282d917b2` | unchanged |

Entry deltas: classification `detail` 2538 -> 1522 (-1016 = 8 x 127),
`gap` 2862, `requirement` 360 and `workaround` 508 unchanged; isolation
3050 -> 2034 (-1016); requirements 360 and design-gaps 2863 unchanged.  In
`inventory-gaps.json` the `gaps` (88) and `unresolved` (87) lists are
equal and only `meta.commit` moves.  `ISO-`/`GAP-`/`REQ-` ids are
index-based, so entries after a removed item renumber even when a count is
flat (hence the requirements/design-gaps byte change).

## Verification

* `cmake --build <build> --target ptoas-vmi-rule-tables`: green, all 32
  products byte-identical.
* `--check-classification` (5135 classified / 5135 expected, 360 req, 2862
  gaps), `--check-registries` (2034 isolation, 360 req, 2863 design-gaps),
  `--check-escape-budget`: all green.
* `--check-td-legality --check-candidates`, `--hand-rows`,
  `--check-coverage --hand-rows`: green.
* `python3 -m unittest discover -s tools/vmi-rulegen/tests`: 118 pass, 0
  fail with the pinned llvm-tblgen 19.1.7.  The two anchor failures earlier
  reports recorded are an environment artifact: this host's `find_tblgen`
  falls back to `/usr/bin/llvm-tblgen-18`, which emits no `!locs`; setting
  `VMI_RULEGEN_TBLGEN` to 19.1.7 makes them pass.
* `check_changed_code.py --base <parent>`: 0 errors, 0 warnings.
* `--check-inventory` keeps its three pre-existing gaps (87 executable rules
  with no declared `emit`, 88 GAP-TEST, 87 unresolved); the re-extracted
  inventory is now drift-free, so its earlier "re-extraction differs" error is
  gone.

## Commits

1. `a5b9a978e` vmi(rules): drop the 8 zero-consumer VMIEmitRule fields
2. `ed613761c` tools(vmi-rulegen): resync the G0-G2 products after the field removal
3. this record

## Remaining / next

The four checker-only fields (`emit`, `emitCount`, `handRows`,
`evidence`) and the reserved checker fields are G4/M0 work: they need the
named-plan registry and typed step-count / cost / provenance carriers before
they can be deleted.  Until those land, deleting any of them breaks
`--check-inventory`, `--check-coverage` or the classification projection
without a replacement.

## Follow-up: the cast-side `variant`

G6 missed `VMIEmitRule.variant`: it is declared only on the cast class and
assigned on four cast records (`R_XF_16_32_LS2_C` = "high",
`R_XF_BF16_F32_CC`, `R_TF_32_16_C_LS2`, `R_TF_BF16_F32_CC` = "preferred").
It is dead on the cast side: `VMIRuleTableEmitter.cpp` projects only the
plural `variants` axis, and no `lib/PTO/Transforms/VMIToVPTO` source reads
it (the runtime `VMIRuleMemDecl.variant` / `bindings.variantId` come from the
memory table and the variant axes).  The only reader was the form-A scan's
mechanical report-cell copy, which now applies to memory rows only.  The
memory class keeps the same-named field and its `bounded` / `lane_stride` /
`contiguous` values in `VMIRuleMemTable.gen.inc`.

Because the name is still live on `VMIMemoryRule`, this is asserted with
cast-scoped tests rather than a `REMOVED_DEAD_FIELDS` entry.  Every
`.gen.inc` product stays byte-identical.
