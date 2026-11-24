<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Consistency-test contract (Gen C)

> NOT IMPLEMENTED. NOT WIRED INTO CI. Design doc section 4.3.

## Independent oracle first (F5)

Before P1 deletes any hand-written table, P0 must freeze the **actual output of
the current hand-written emitter** into
`test/lit/vmi_new/rulebase/golden/<RuleId>.pto` (IR + CHECK + runtime/IR
expectations). Gen C reads its expected sequence from golden. Generating both the
input and the expectation from the same rule (the old self-proving scheme) is
forbidden.

## What is generated

For every solverVisible rule R:

1. test/lit/vmi_new/rulebase/<RuleId>.pto
   - input IR built from R.shape + R.srcLayout + R.dstLayout (minimal shape);
   - CHECK sequence **from golden**, in order, including free steps
     (vbitcast etc.) and `CHECK-NOT: pto.vmi.`;
   - `CHECK-LABEL: @rule_<RuleId>`.
   - For AnyLayout/SameAsSrc rules (F4), one case per concrete anchor layout L
     the rule claims.

For every rule with `ruleKind = "illegal"` (F3):

2. test/lit/vmi_new/rulebase/<RuleId>_neg.pto
   - input IR built **exactly from the rule's `VMIProhibition` probe**
     (`srcBits`/`dstBits`/`srcCounts`/`dstCounts`/`shape`/`srcLayout`/
     `dstLayout`/`relation`), so it is guaranteed to hit the intended
     rejection path (e.g. 16->8 sitofp; 16->32 bitcast with ls(2) source;
     same-width cast with distinct layouts, or with N=64 vs N=128 arity);
   - `CHECK: <prohibition.expectedDiagnostic>` — the **exact implementation
     string** (e.g. `unsupported sitofp source/result width relation`). The
     expectation is never re-authored from the rule.

## Checks (CI)

- `--check-anchors --commit 30ade73a3`: every `file:line` anchor in the design
  doc exists and matches (F1).
- `--check-dispatch`: for every Layer 1 probe `(src,dst,unified)` the
  largest-priority matching rule is **unique**; guard overlap is allowed as long as
  priority breaks the tie (equal top priority = fail) (F12).
- **已删除：**`--check-dispatch` 随 Layer-1 范围边界收口于 commit `bf86bb35e` 移除（Layer-1 保持 C++，FINAL 用户决策）；该检查不再存在。
- `--check-candidates`: static, no two candidates share
  `(op, packedClass, srcBits, dstBits, shape, srcLayout, dstLayout, rank, priority)`
  (fail closed); probe, the winner over
  `(op, packedClass, srcBits, dstBits, shape, srcLayout, dstLayout)` (dst explicitly
  bound; `SameAsSrc` fixes dst=src) is unique under `(rank asc, priority desc,
  RuleId)` (F4/N1, design doc 3.2).
- `--check-coverage --hand-rows <json> [--phase P]`: input must have
  `coverageReady=true` and an oracle-derived `ops[]` on every `kind=layout` row
  (canonical JSON, design doc 6.6.2; fail closed otherwise). Forward, every row with `phase(row) <= P` is covered by
  `Rules_{<=P}` (`union_R (Exp(R) ∩ Exp(row)) = Exp(row)`); reverse, every
  legal/identity/alternative `solverVisible` rule has a non-empty `handRows`
  whose rows exist and at least one satisfies `Exp(rule) ⊆ Exp(row)`; the tool
  also recomputes `phase(row) = min { p : Rules_{<=p} covers Exp(row) }` and
  compares it (design doc 6.6.3). 1:1 is **withdrawn** as a deletion condition.
  Manifest frozen at `../coverage/hand-rows.pinned.json` (schema
  `../coverage/hand-rows.schema.json`, `vmi-hand-rows/2`), produced by
  `--freeze-hand-rows --commit 30ade73a3`.
- `--check-drift`: regenerate Gen A/B and byte-diff against the tree. This is
  what stops a second hand-edit -> table drift.
- `--check-no-handwritten-emit --phase <P>`: dual-track; read the **migration
  manifest** (scope op -> forbidden symbols + registrations + required drive
  entry, design doc 7.5) and assert (1) every forbidden symbol is absent and
  (2) the only registration per migrated op is the generated drive entry. No
  source-level body analysis is attempted.
- `--emit-migration-metrics <out>`: report `H_op`, `H_sym`, `C_fwd`,
  `E_equiv`, `R_td` per phase, mechanically from the manifest, the registration
  dump, and the existing lit/drift/byte-diff runs; a phase is complete only at
  0 / 0 / 100% / 1 / 100% in scope (design doc 8.4, one-to-one with 7.5).
- `--freeze-anchors`: scan inline anchor shorthands and (re)emit the anchor
  manifest; load-bearing anchors must carry symbol + regex (F1).
- `--schema-version`: must equal VMICommon.td's schema_version (F19).
- `--strict`: all of the above in one command.

## Oracle phase switch (F20)

- P0: the hand-written **query functions** are the coverage oracle, named by
  op: `getCastLayoutFacts` (SolverQueries.inc:97) for the 8 cast ops,
  `getSameWidthCastLayoutFact` (SolverQueries.inc:183) for same-width cast, and
  `getBitcastLayoutFactsForLayout` (Bitcast.inc) for bitcast. `LegalOracle(cell)=
  success(query(cell))`; `TableLegal = union over alias=legal rows + same-width/
  bitcast anchors`; the gate asserts the biconditional over the finite cell
  universe `U` (outside the table = illegal, and no legal cell outside the table),
  not a row-text diff; 1:1 is withdrawn (N3, design doc 6.6 / 7.2).
- P1 onward: the coverage oracle becomes golden IR + dispatch probes, because
  the tables start being deleted; Gen B runs in drive mode and the in-scope
  hand-written emit paths are gone (design doc 4.2, 7.5).

## First-class gates (design doc 7.2 and 7.5, P1)

- test/lit/vmi_new all green; vpto suite green.
- Recorded four-arm baseline 617/573/44 unchanged; archived at
  `../baseline/README.md` (N4; commit 9e4e8b6ab, failure set
  `../baseline/lit-vmi_new-Tn.fails.txt`). `E_equiv = 1` iff discovered=617
  and the failure set is a subset of the archived one.
- assign/lower IR byte-identical on the recorded corpus.
- compute_y1 does not regress (design log 19.180).
- Boundary test: a c()->c() truncf rule whose emit has no compaction step must
  be rejected (design doc 6.1). The single live rule R_TF_32_16_C_LS2 declares
  c()->ls(2) with consumerContract = "pk_b32"; grep the skeleton README for the
  rejected option B.
- **Migration-complete acceptance (design doc 7.5)**: the in-scope cast/convert
  hand-written emit paths are deleted and emission goes through the interpreter;
  row-expansion coverage is 100% before any table deletion (1:1 withdrawn); golden IR +
  `--check-drift` green with byte-identical assign/lower IR; and
  `--check-no-handwritten-emit --phase P1` passes. Gen B is in drive mode.
