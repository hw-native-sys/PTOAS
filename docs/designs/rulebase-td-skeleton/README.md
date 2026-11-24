<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase — TableGen skeleton (NOT part of the build)

> **THIS DIRECTORY IS NOT WIRED INTO CMake OR THE BUILD.**
> No file here is compiled, generated, installed, or tested by CI.
> It exists to hold the concrete TD fragments and the generator/test contracts
> described by [../vmi-lowering-rulebase-td-design.md](../vmi-lowering-rulebase-td-design.md).
> Adding it to CMake or invoking the generator is a **separate, later** change.

> **Relocated (source + tool data).** The executable TableGen sources
> (`VMICommon.td`, `VMICastConvertRules.td`, `VMIMemoryRules.td`,
> `VMILegalityRules.td`, `VMIUnifiedDispatch.td`) now live in
> `lib/PTO/Transforms/VMI/rules/`, beside the components they model, and the
> generator's frozen data moved to `tools/vmi-rulegen/data/`. This directory
> keeps the historical findings, the design contracts, and the four-arm lit
> baseline. The Layout table below is the pre-relocation snapshot.
> **已删除：**`VMIUnifiedDispatch.td` 随 Layer-1 范围边界收口于 commit `bf86bb35e` 移除（Layer-1 保持 C++，FINAL 用户决策）；上方清单保留该文件名仅为历史记录。

## Authoritative tree (F1)

This section is a **pre-relocation snapshot**: the findings in this directory
were written against commit `30ade73a3` of
`feature/vmi-layout-solver-cost-rework`, and their `file:line` anchors are
relative to that commit. The live sources have since moved to
`lib/PTO/Transforms/VMI/rules/` (see the relocation note above), so do not
resolve anchors here against the current HEAD. The main-repo worktree is the
downstream port target; it keeps no second copy.

## Purpose

The design doc fixes the rulebase schema and the first class (cast/convert).
This directory carries the same content as compilable-shape TableGen fragments
plus the interfaces that a future generator and the consistency tests must
honour. It is a skeleton: classes plus the **P1 minimal subset** (8 Layer 1
rules + the dense cast backbone) and the rules added for review finding F2.
The row -> rule coverage gate (`--check-coverage`) was removed with the
tool-only `VMIEmitRule.phase` / `handRows` fields it read; see
`closure-h-tool-only-field-removal-findings.md`.

## Layout (schema merged, simplification 3)

| File | Content | Design doc |
|---|---|---|
| VMICommon.td | schema: layout pattern (AnyLayout/SameAsSrc), mult expr, emit step, evidence/cost attr/intrinsic formula, guard, Layer 2 rule, Layer 1 rule | §2 |
| VMICastConvertRules.td | first-class cast/convert rules (P1 subset + F2 rows; P2/P3 marked) | §6.3 |
| VMIUnifiedDispatch.td | Layer 1 unified->legacy dispatch (priority, F12) | §3.1 |
| generators/README.md | generator interface contract (Gen A/B/C) | §4 |
| tests/README.md | consistency-test contract (golden oracle, Gen C, coverage) | §4.3 |
| coverage/hand-rows.pinned.json | pinned cast-legality row manifest (the coverage/phase fields are historical) | §6.6 |
| baseline/README.md (+ Tn failure set) | archived `E_equiv` baseline 617/573/44 (N4) | §7.2 / §8.4 |

> **已删除：**表中 `VMIUnifiedDispatch.td` 一行所述机制随 Layer-1 范围边界收口于 commit `bf86bb35e` 移除（Layer-1 保持 C++，FINAL 用户决策）；该 TD 文件与 `--check-dispatch` 均不再存在。

The design doc remains the source of truth. Doc/skeleton drift is caught by a
schema-lint test planned for P0 (F15). If a fragment and the doc disagree, the
doc wins and the fragment is a bug.

## Declaration / Procedure boundary (design doc section 8)

The rulebase owns layout legality **and** lowering emission, expressed as **TD
data plus one shared interpreter**, never as per-op emitted C++:

- Declared in TD: legality, the ordered emit template, per-step multiplicity,
  the absorption condition, cost attributes, and dispatch (design doc 8.1).
- Kept in the shared procedure library / interpreter, driven only by that data:
  the part/chunk loop skeleton, mask setup, address arithmetic, normalization
  (adjacent-bitcast folding, pack/unpack cancellation, CSE), and candidate
  selection with fallback (design doc 8.2).
- **Forbidden**: a per-op hand-written emission sequence once the op is
  migrated. Gen B is assert mode at P0 and becomes **drive mode** from P1
  (design doc 4.2); the in-scope hand-written emit paths are deleted in the same
  change (design doc 7.5).
- Per-phase completeness is reported as `H_op` / `H_sym` / `C_fwd` / `E_equiv` /
  `R_td` (design doc 8.4, mechanically computed from the migration manifest and
  the pattern-registration dump) and must reach 0 / 0 / 100% / 1 / 100% in scope.
  The five metrics correspond one-to-one with design doc 7.5.

## Width pair, rank and row-level coverage (N1/F4/F2)

- Every `VMIEmitRule` carries an explicit `(srcBits, dstBits)` storage-width pair
  (`list<int>`, positional: `srcBits[i]` pairs with `dstBits[i]`; both empty =
  a relation matched by `P_SameWidth` / `P_WidthChanging`). The pair is part of the
  candidate match-key, so rules that share (op, packed class, srcLayout, dstLayout) but
  differ in width no longer collide (final review N1/F4).
- `rank` is a TD field; the normative order is `identity=0 < legal=1 <
  alternative=2` and the generated table sorts by it (F4/N6).  The tool-only
  `ruleKind` carrier and its `VMIRankOf` map were removed with the
  `--check-coverage` gate.
- `phase`, `handRows`, `solverVisible` and `prohibitions` were tool-only
  carriers removed with the gates that read them (closure-h).  The frozen
  `coverage/hand-rows.pinned.json` stays as the independent cast-row legality
  oracle for `--check-td-legality`; it is no longer re-frozen from the rules.
- `E_equiv`'s baseline is archived under `baseline/` (Tn 617/573/44 at commit
  9e4e8b6ab, with the 44-name failure set) (N4).
- `pto.vpack` is not free: `E_Pack.free = 0` (N2).

## Rejected alternative (F16, was a live rule)

The former `R_TF_32_16_C_C_B` (keep `c() -> c()` and add compaction steps
`[Cvt:EVEN]x2, BI->i16, DIL(LOW), BI->bf16`) is **rejected** in favour of the
physically faithful single live rule `R_TF_32_16_C_LS2` (`c() -> ls(2)` with
`consumerContract = "pk_b32"`, design doc §6.1). If it is ever re-enabled, it
must set `alternativeOf = "R_TF_32_16_C_LS2"` so the two are mutually exclusive.
`R_TF_32_16_C_C_A` was folded into `R_TF_32_16_C_LS2`.

## How this is meant to be wired later (not now)

1. Add the TD files to a TableGen target (MLIR backend or an independent
   parser) under tools/vmi-rulegen; first run the llvm-tblgen smoke test (F18).
2. Run the generator in shadow mode (P0): freeze the hand-written emitter output
   as the **golden oracle** (F5); Gen B runs in assert mode and Gen A must diff
   clean against the hand-written tables in
   `lib/PTO/Transforms/VMI/VMILayoutSupport*.inc`.
3. Only then start P1 (cast/convert) per design doc 7.2: Gen B switches to
   **drive mode** (the interpreter executes the TD emit template) and the
   in-scope hand-written emit paths are deleted in the same change (design doc
   7.5).

Until step 1 happens, nothing here affects ptoas or any test.

## Provenance

- Design: docs/designs/vmi-lowering-rulebase-td-design.md (same tree)
- Reference implementation tree: this worktree @ 30ade73a3
- Measurements: ~/ptmp/lowered_eval/REPORT.md, ~/ptmp/conversion_premium/REPORT.md,
  ~/ptmp/layout_register_inflation/SUMMARY.md, design log §19.170-19.181.
- Review: ~/ptmp/design_review/REVIEW.md (F1-F20).