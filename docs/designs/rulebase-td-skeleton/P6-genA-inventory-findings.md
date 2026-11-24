<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI rulebase P6 Gen A: solver legality/cost inventory and first slice

> Status: **the cast-legality class is switched to the generated artifact**. The
> 45 `kLegalCastLayoutPatterns` rows are generated from the TD rulebase into
> `lib/PTO/Transforms/VMI/VMIRuleSolver.gen.inc` as the verbatim aggregate
> initializer body, and `VMILayoutSupportCastTables.inc` includes it inside the
> array; row identity comes from the frozen `coverage/hand-rows.pinned.json`
> manifest, not the tree. The intrinsic-cost declarations moved to the separate
> bypass `lib/PTO/Transforms/VMI/VMIRuleSolverCosts.gen.inc`. `--gen-solver`
> emits both; `--check-drift` byte-compares them against the tree and
> byte-compares the rule-derived cast-legality rows against the frozen manifest
> (an independent source). The remaining legality/preference carriers are
> inventoried below and deliberately left hand-written.

- Authoritative tree: `.work/upstream-port/workspaces/port-upgrade-recon`,
  branch `feature/vmi-layout-solver-cost-rework`, base `6e8eac0f4` (P5 b10).
- Design anchors: §4.1 (solver legality + cost, design doc line 714), §4.4
  (generator interface, line 831); hand carriers under
  `lib/PTO/Transforms/VMI/VMILayoutSupport*.inc`.

## 1. Inventory: legality and cost carriers

Anchors are current-tree line ranges. "TD" means the pinned
`docs/designs/rulebase-td-skeleton` cast skeleton read by
`tools/vmi-rulegen`; "runtime rulebase" means `s1_rulebase.py`, the migrated
P2/P3/P4/P5 single source that has **no pinned TD records**.

| # | Carrier | Anchor | Kind | Source | Gen A |
|---:|---|---|---|---|---|
| 1 | `kLegalCastLayoutPatterns` | CastTables.inc:139-202 | legality (cast) | TD rules | **generated, 45/45** |
| 2 | `getCastIntrinsicRearrangementCost` | SolverCosts.inc:73-117 | cost F_GroupSlotWiden | TD `intrinsicCost` ref + procedure body | **declaration generated, 3/3 rules**; body stays a procedure |
| 3 | `ChainSurchargeV7` coefficients | VMICommon.td:394-409 | cost (alpha/beta/gamma/delta) | TD def | **generated (4, 2, 0, 0)** |
| 4 | `kLegalMaskGranularityCastLayoutPatterns` | CastTables.inc:204-248 | legality (mask granularity) | runtime rulebase (P3), no TD | hand (deferred) |
| 5 | `kSpineScopedLegalCastLayoutPatterns` | SpineTables.inc:73-84 | legality (spine-scoped cast) | cast rules + a solver peephole predicate | hand (deferred) |
| 6 | `kPreferredCastLayoutPatterns` | CastTables.inc:61-104 | preference | preference policy, `preferencePenalty=0` in TD | hand (deferred) |
| 7 | `kPreferredLaneStrideNarrowCastLayoutPatterns` | CastTables.inc:106-114 | preference | same | hand (deferred) |
| 8 | `kHighPriorityCastLayoutPatterns` | CastTables.inc:116-137 | preference / high priority | same | hand (deferred) |
| 9 | `kVdintlvLayoutPatterns`, `kVintlvLayoutPatterns` | CastTables.inc:250-274 | legality (interleave) | runtime rulebase (P4) | hand (deferred) |
| 10 | `kGroupBroadcastLayoutPatterns` | GroupBroadcastTables.inc:22-69 | legality (group broadcast) | runtime rulebase (P5) | hand (deferred) |
| 11 | `kEnsureLayoutPatterns`, `kEnsureMaskLayoutPatterns`, `kGeneratedMaskStagingPatterns`, `kGroupBlockClassPatterns`, `kGroupReduceLayoutPatterns` | Tables.inc:25-232 | emission support + legality | runtime rulebase (P3/P5) | hand (deferred) |
| 12 | `kDenseLoadLayoutPatterns`, `kDenseStoreLayoutPatterns`, `kGroupLoadLayoutPatterns`, `kGroupSlotMemoryLayoutPatterns`, `kGroupStoreLayoutPatterns` | Tables.inc:235-462 | legality (memory) | runtime rulebase (P2) | hand (deferred) |
| 13 | `kVselrLayoutPatterns`, `kVexpdifLayoutPatterns`, `kVdhistLayoutPatterns` | Tables.inc:464-519 | legality (special) | runtime rulebase (P5) | hand (deferred) |
| 14 | `getMaskGranularityIntrinsicCost` | SolverCosts.inc:124-178 | cost F_MaskGranularity | procedure body; no rule references it yet | hand (deferred; 0 rules) |
| 15 | `getMaskPhysicalCarrierLayout`, `getMaskPhysicalGranularity` | SolverCosts.inc:28-66 | cost support procedure | solver-specific | hand (no table) |

**Generable ratio for the first class:** 45/45 cast-legality rows (100%) and
3/3 landed intrinsic-cost declarations. The other seven legality families and
the two preference families (rows 4-13) are not generated in this slice.

## 2. Why the deferred carriers cannot be generated yet

1. **No pinned TD records.** Rows 4, 9-13 belong to the P2/P3/P4/P5 ops whose
   single source is `s1_rulebase.py` (`S1_RULES` + `MEMORY_RULES`), not the
   pinned cast `VMICastConvertRules.td`. Gen A reads the TD, so it cannot see
   those rules. The next slice is to teach Gen A the runtime rulebase (or to
   mirror it in TD), then emit those families.
2. **Solver-specific predicate.** Row 5's rows are only reachable through the
   direction-spine peephole in `VMILayoutAssignment`; that membership is not a
   rule field (the rules do not carry a "spine-scoped" bit), so it is a solver
   policy, not rulebase data.
3. **Preference policy.** Rows 6-8 are layout *ordering*, not legality. Every TD
   rule carries `preferencePenalty = 0`; the effective penalties are chosen in
   `VMILayoutPlanner.cpp:1349-1483`. Generating them requires moving that policy
   into a TD field first.
4. **Procedure bodies.** Rows 2/14/15 are procedures that compute a price from
   physical arity / granularity, not row tables. Design doc §4.1 keeps them as
   shared procedures (`evalFormula`); only the formula ref and its required
   bindings are data, and that part is generated.

## 3. Generator and drift check

- `tools/vmi-rulegen/vmi_rulegen/gen_solver.py`: derives the 45
  cast-legality rows from the solver-visible
  `legal`/`identity`/`alternative` rules (design doc 4.1),
  expanding the symbolic `GS_IDENT_2_4_8` set to `gs(2)/gs(4)/gs(8)`
  and deriving a row's `Any` class when its owning rules exhaust
  `expand_class`. Rows render as `LegalCastLayoutPattern` aggregate
  initializers in pinned manifest order; row identity comes from
  `load_manifest_hand_rows` over `coverage/hand-rows.pinned.json`.
- `--gen-solver [out]` writes the switched
  `lib/PTO/Transforms/VMI/VMIRuleSolver.gen.inc` (included by
  `VMILayoutSupportCastTables.inc`) and the still-bypass
  `lib/PTO/Transforms/VMI/VMIRuleSolverCosts.gen.inc`.
- `--check-drift` (design doc 4.4) (a) regenerates both artifacts and
  byte-diffs them against the tree, and (b) renders the frozen manifest
  `legal` rows and the generated rows through one canonical projection and
  byte-diffs them. A stale artifact or a differing row fails closed.

Real output at this base:

```text
$ python3 tools/vmi-rulegen/vmi-rulegen --gen-solver
[OK] gen-solver -> lib/PTO/Transforms/VMI/VMIRuleSolver.gen.inc
[OK] gen-solver -> lib/PTO/Transforms/VMI/VMIRuleSolverCosts.gen.inc
    legalRows=45 costRules=3 anchors=0

$ python3 tools/vmi-rulegen/vmi-rulegen --check-drift
[OK] check-drift
    artifacts=lib/PTO/Transforms/VMI/VMIRuleSolver.gen.inc,lib/PTO/Transforms/VMI/VMIRuleSolverCosts.gen.inc legalRows=45 handLegalRows=45 costRules=3
    metrics: {"costRules": 3, "handLegalRows": 45, "legalMismatches": 0, "legalRows": 45, "surcharge": "ChainSurchargeV7"}
```

Negative test: appending one byte to `VMIRuleSolver.gen.inc` makes
`--check-drift` fail with "is stale; run --gen-solver ... (regenerated
4159 bytes vs checked-in 4160)".

## 4. Switch status and next step

The cast-legality class is switched: the product include is
`VMILayoutSupportCastTables.inc`, the generated body is checked in, and the
recompiled `libPTOASCompiler.so`/`pto-test-opt` are **byte-identical
to the pre-change build** (md5 `65bc9bb1...` / `5f476e33...`), which
is the strongest possible behaviour-preservation evidence. Ninja really
recompiled `VMILayoutSupport.cpp.o` (its depfile lists
`VMIRuleSolver.gen.inc`) and relinked both artifacts.

Next: connect the P2/P3/P4/P5 legality families carried by
`s1_rulebase.py` (the mask-granularity, interleave, group-broadcast,
ensure-layout/group-reduce, memory and vselr/vexpdif/vdhist tables in
`VMILayoutSupportTables.inc`/`VMILayoutSupportGroupBroadcastTables.inc`)
to Gen A, one family per commit. Those rows have no TD records yet; Gen A must
learn the runtime rulebase (or the rows must be mirrored in TD) and their
identity must come from a frozen manifest covering those arrays. Until then the
only generated class stays the cast-legality table, and `--check-drift`
keeps it equal to the frozen manifest.

## 7. Follow-up landed (the P2-P5 record model and the full switch)

The legality-row record model, the frozen P2-P5 manifest and the per-family
switch landed; see
[P7-genA-legality-rows-findings.md](P7-genA-legality-rows-findings.md). All 28
families (313 rows) now include a generated body and `--check-drift` covers
them against `coverage/legality-rows.pinned.json`. The rebuilt
`libPTOASCompiler.so` / `pto-test-opt` are byte-identical to the pre-switch
build.

## 5. Verification at the switch commit

| Gate | Command | Result |
|---|---|---|
| Generated table | `--check-cpp-rule-table` | in sync (cast 118 rules, memory 67 rows) |
| Candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| Coverage P2 | `--check-coverage --hand-rows hand-rows.pinned.json --phase P2` | forwardRows=87, reverseRules=62, phaseMismatches=0 |
| Gen A emit | `--gen-solver` | legalRows=45 costRules=3 anchors=0 |
| Gen A drift | `--check-drift` | legalMismatches=0, surcharge=ChainSurchargeV7; exit 0 pass / 1 on a one-byte artifact append |
| Handwritten emit P5 | `--check-no-handwritten-emit --phase P5 --registry-dump` | scopeOps=79, **H_op=2 / H_sym=2** (the pre-existing 9 `lowerRule_<RuleId>` template-string tool-limitation errors plus the two documented dense load/store residual errors) |
| Shadow three-level | `--shadow-run` | 288/288 bound and emittable, 95/95 cases, L1/L2/L3 = 1.0 |
| Shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103 |
| Shadow byte diff N=10 | `--shadow-byte-diff --runs 10` | 38/38 entries, 380/380 identical, deterministic |
| lit vmi_new + vpto | `llvm-lit -s -j 16 vmi_new vpto` | 1247 discovered, 1194 passed, 53 failed; vmi_new 617/565/52, vpto 630/629/1; failure names identical to the pre-change and DP arms (only_in_* = 0) |
| A/B first segment | corpus replay of every vmi_new RUN first segment | 792/792 segments over 617 files byte-identical after temp-path normalization |
| Rebuild identity | recompile + relink, compare md5 | object rebuilt (depfile lists the generated include), final .so/pto-test-opt md5 unchanged |
| Compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, errors=0, warnings=0 |

The shadow reports and generated artifacts were written identically, so the
switch introduced no observable behaviour change.

## 6. Step-2 blocker: the runtime rule model has no legality-row records

The P2-P5 legality tables can not be connected to Gen A yet, because their row
data does not exist in `s1_rulebase.py` in a form Gen A can read without
copying the hand table (which would make `--check-drift` self-certifying):

- The runtime rulebase has two granularities, neither of which is the legality
  row.  `Rule` (S1_RULES) is one *emission* rule per op/variant, carrying
  `src_bits`/`dst_bits`/`src_layout`/`dst_layout`/`packed`
  and a hand-emitter list, but no element counts, chunk counts, or
  priority/preference fields.  `MemRule` (MEMORY_RULES) is one emission
  rule per memory op carrying only `op`, a wildcard `result_layout`, a
  `procedure`, a `guard` and a `variant`.
- The legality arrays are many rows per op with richer fields
  (`kGroupBroadcastLayoutPatterns`: 26 rows with block/source/result/bits/
  integerOnly; `kVselrLayoutPatterns`: 6 rows with three element counts and
  three chunk counts each; `kVexpdifLayoutPatterns`: 6 rows with a
  `preferred` flag; `kVintlv`/`kVdintlv`: chunk patterns and
  `maxPhysicalParts`; `kDenseLoadLayoutPatterns` and the other memory
  tables: element bits per row).  None of those fields is a rule field, so the
  rules can not derive the rows.
- There is also no frozen manifest for those arrays.  `hand-rows.pinned.json`
  covers only `VMILayoutSupportCastTables.inc` (`ARRAY_SYMBOLS` in
  `sources.py`); `--freeze-hand-rows` parses only that table.  Row
  identity for the other arrays would have to be frozen the same way before a
  switch.

Concrete next step: add a legality-row record model to the runtime rulebase (one
record per hand row: op, element bits, element/chunk counts, layout pair,
type/flags, and its `handRows` anchor), freeze a manifest covering the P2-P5
tables, then generate each family's array body and switch it in one commit with
the same gate battery as the cast class.  Until that data model exists, the P2-P5
arrays stay hand-written and `--check-drift` does not cover them.
