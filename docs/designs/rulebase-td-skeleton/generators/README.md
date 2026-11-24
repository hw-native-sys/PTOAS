<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Generator interface contract (Gen A / Gen B / Gen C)

> Gen A switched its cast-legality class: `tools/vmi-rulegen --gen-solver`
> emits `VMIRuleSolver.gen.inc` as the aggregate-initializer body
> `VMILayoutSupportCastTables.inc` includes inside `kLegalCastLayoutPatterns`
> (row identity from the frozen hand-rows manifest), so that class IS WIRED INTO
> THE BUILD. The intrinsic-cost declarations stay in the bypass
> `VMIRuleSolverCosts.gen.inc`. The P2-P5 legality/preference carriers are also
> switched: `--gen-legality` writes one include per family and `--check-drift`
> checks them against `../coverage/legality-rows.pinned.json` (see
> [../P7-genA-legality-rows-findings.md](../P7-genA-legality-rows-findings.md)).
> Gen B is implemented in
> `--emit-cpp-rule-table`; Gen C in the shadow/lit drivers. See
> [../P6-genA-inventory-findings.md](../P6-genA-inventory-findings.md). This
> file specifies what the generator must consume and emit; see design doc
> section 4.

## Inputs

- The .td fragments in ../ (VMICommon.td, VMICastConvertRules.td,
  VMIUnifiedDispatch.td). The schema file is merged (simplification 3).
- **已删除：**`VMIUnifiedDispatch.td` 随 Layer-1 范围边界收口于 commit `bf86bb35e` 移除（Layer-1 保持 C++，FINAL 用户决策）；它不再是生成器输入。
- The pinned anchor commit for `--check-anchors`: `30ade73a3`.
- Every rule carries `srcBits`/`dstBits` (positional storage-width pair; both
  empty = relation; relation expanded by `P_SameWidth`/`P_WidthChanging` over
  `Bits={8,16,32,64}`), `rank`, and `phase` (P1/P2/P3). `RankOf` is total:
  identity=0 < legal=1 = illegal=1 < alternative=2; the generator asserts
  `rank == RankOf(ruleKind).rank` for every rule (N1/F4/N6). The static candidate
  match-key is `(op, packedClass, srcBits, dstBits, canonical(shape),
  canonical(srcLayout), canonical(dstLayout))`; two candidates collide only when the
  key and `rank` and `priority` all match. Probe uniqueness binds both `dst` and the
  concrete shape and picks the single `(rank asc, priority desc, RuleId)` winner.
- `handRows` on each rule lists the pinned hand-table rows (`alias:line[-end]`)
  that back it; the frozen coverage manifest is
  `../coverage/hand-rows.pinned.json` (schema `../coverage/hand-rows.schema.json`).
- The `schema_version` in VMICommon.td (currently "1.0"); the CLI must be
  invoked with a matching `--schema-version` (F19).
- A generator config that pins schema_version, the anchor commit, and the
  measured-price evidence version. The chain-surcharge coefficients are **not**
  configurable: they are read from the TD def `ChainSurchargeV7` (design doc
  4.1, F7/F8), the single source of alpha/beta/gamma/delta.
  ~~~yaml
  schema_version: "1.0"
  anchor_commit: "30ade73a3"
  evidence_version: "19.178"   # measured per-step price (evidence only)
  ~~~

## CLI

~~~text
tools/vmi-rulegen
  --td <dir>             input directory
  --gen-solver <out>     Gen A: VMIRuleSolver.gen.inc
  --gen-dispatch <out>   Gen B: VMIRuleLoweringDispatch.gen.inc (P0 assert / P1 drive)
  --gen-lit <dir>        Gen C: test/lit/vmi_new/rulebase/<RuleId>.pto
  --gen-golden <dir>     P0: freeze hand-written emitter output as golden oracle (F5)
  --emit-migration-metrics <out>  per phase: H_op / H_sym / C_fwd / E_equiv / R_td (8.4)
  --check-anchors --commit <sha>   anchors valid at the pinned commit (F1; syntax in
                                   the design doc header: alias:line[#symbol][@{regex}])
  --freeze-anchors       scan inline anchor shorthands and (re)emit the anchor manifest (F1)
  --check-dispatch       exactly one Layer 1 rule matches each probe (F12)
  --freeze-hand-rows --commit <sha> <out>  freeze the pinned hand rows into the
                         coverage manifest (JSON; schema ../coverage/). Must write
                         elementCount and the oracle-derived per-row ops[], and derive
                         phase(row) from the TD rule phases; coverageReady must be true
                         Output is canonical JSON (design doc 6.6.2): recursive object-key
                         sort, 2-space indent, LF, UTF-8, integer-only numerics, no
                         timestamps/host paths; --check-drift/--check-coverage byte-compare
                         this form.
  --check-candidates     static: no two candidates share (match-key, rank, priority),
                         where match-key = (op, srcBits, dstBits, shape, srcLayout,
                         dstLayout); probe: exactly one Layer 2 rule wins after rank
                         (identity before legal) + priority (F4/N1)
  --check-coverage --hand-rows <json> [--phase P]
                         requires coverageReady=true and per-row ops[]; forward: every
                         row with phase(row) <= P is covered by Rules_{<=P}; reverse:
                         rule -> >=1 row with Exp(rule) ⊆ Exp(row); recompute and
                         compare phase(row) per design doc 6.6.3 (F2/N9)
  --check-no-handwritten-emit --phase <P>  read the migration manifest: forbidden symbols
                         absent + only generated drive entry registered (7.5/8.4)
  --check-drift          regenerate and byte-diff against the tree
  --schema-version <v>   must equal the .td schema_version (F19)
  --strict               non-zero exit on any check failure
~~~

> **已删除：**`--check-dispatch`（及其 `VMIUnifiedDispatch` Layer-1 机制）随 Layer-1 范围边界收口于 commit `bf86bb35e` 移除（Layer-1 保持 C++，FINAL 用户决策）；上方 CLI 清单保留该行仅为历史记录。

## Gen A output contract

Existing query functions keep the exact signatures the solver already calls; see
design doc section 4.1. Gen A additionally emits the new candidate-enumeration
interface `enumerateCandidates` returning `VMIRuleCandidate` (state Priced /
NotPriceable). Per-candidate cost is folded as:

~~~text
base(s)       = 0 if s.free else 1       // V7 count: one dynamic instruction
dyn(s)        = eval(s.mult, bindings)   // explicit; no implicit chunk scaling
cost_base(R)  = SUM_{s in R.emit} base(s) * dyn(s)
dynKind(R,k)  = SUM_{s in R.emit, s.kind == k} dyn(s)
cost_chain(R) = alpha * dynKind(R,"merge") + beta * dynKind(R,"interleave")
              + gamma * dynKind(R,"pack")  + delta * dynKind(R,"store")
cost(R) = cost_base(R) + cost_chain(R) + evalFormula(R.intrinsicCost, bindings)
        + R.preferencePenalty
~~~

- Single source (F7/F8): cost(R) = base + chain surcharge + intrinsic formula +
  preference penalty. The per-step `costAttr` is **evidence only** (the measured
  19.178 price) and is never summed; alpha/beta/gamma/delta come only from the TD
  def `ChainSurchargeV7` (never from this config file).
- `cost_base` consumes per-step `mult` only and does **not** consume
  `rule.emitCount`. `emitCount` is the Gen B loop bound and a Gen C assertion
  (`eval(R.emitCount) == sum_s eval(s.mult)`), because `base`/`cost_chain` are
  per-step (free flag and kind) and a rule-level total cannot be apportioned
  across heterogeneous steps (design doc 2.4 / 4.1).
- `pto.vpack` is not free: `E_Pack.free = 0` (N2).
- `R.intrinsicCost` is a typed `VMICostFormula` ref (F_None / F_GroupSlotWiden /
  F_MaskGranularity); required bindings include numGroups for F_GroupSlotWiden.
- A candidate whose required bindings are not yet available is returned as a
  `VMIRuleCandidate` with `state = NotPriceable` and a non-empty `missing` list;
  it must not be priced as 0 (design doc 4.1).
- Rules with solverVisible = 0 must not appear in any Gen A table.

## Gen B output contract

Two modes, one generated dispatch unit.

**P0 - assert mode (shadow).**

- Keep the existing hand-written dispatch/emitter if chain; emit a table
  `VMI_RULE_ASSERT(RuleId, StepIndex, Op, Mult)` and make each emitter assert
  its step against the rule.
- Candidate order is `ruleKind` rank first (**identity before legal**), then
  `priority` descending, so an equal-width input is claimed by the identity rule
  before any widening rule (design doc 3.2, F4).
- Complete the assertions: `VMI_RULE_STEP_COUNT(RuleId, N)` plus contiguous
  index coverage 0..N-1; run them in the CI assertions build (F6).
- Also emit the Layer 1 rename/skip table so the hand-written
  VMILowerUnifiedToLegacy.cpp if chain can be deleted in the same change.

**P1 onward - drive mode (normative).**

- Gen B no longer only asserts: for each rule it emits a drive entry that calls
  the shared interpreter; it does not expand a per-op C++ emitter:

  ~~~text
  lowerRule_<RuleId>(state, anchor) =
      Interp::run(ruleTable[RuleId], state, anchor, procedureLib)
  ~~~

- The interpreter binds the shape, evaluates emit/mult, materializes the
  part/chunk loop, masks and addresses, normalizes (bitcast folding,
  pack/unpack cancellation, CSE), and selects with fallback (design doc 8).
- Switch rule: an op moves from assert to drive exactly when its phase starts
  and its hand-written emit path is deleted in the same change;
  `--check-drift` plus `--check-no-handwritten-emit --phase P` enforce it
  (design doc 7.5).
- Same single source: assert tables and drive entries come from the same
  `VMIEmitRule.emit/mult/predicates`; the interpreter reads the generated records and
  copies no field. Correctness is judged by the independent golden IR (Gen C),
  not by the rules themselves.

## Gen C output contract

See ../tests/README.md. Positive expectations come from the frozen **golden
oracle**, not from `R.emit` (F5). Negative inputs are built from each illegal
rule's typed `VMIProhibition` probe, and the CHECK is that prohibition's
`expectedDiagnostic` (the exact implementation string, F3).
