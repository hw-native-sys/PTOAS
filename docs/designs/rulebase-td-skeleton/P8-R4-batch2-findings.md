<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# P8-R4 batch 2 findings: TableGen as the legality-row source

Branch feature/vmi-layout-solver-cost-rework; parent commit 4e1252717.

## Landed

* Schema: `VMILegalityRow<family, index, anchor, fields>` (`VMICommon.td`).
  TableGen has no heterogeneous typed list, so a row stores its ordered
  PatternDSL tokens as `list<string>`; the shared `legality.FamilySpec` parser
  recovers the typed values, so a wrong token or a forgotten field fails the
  pinned comparison. Typed per-field records are the follow-up.
* Records: `VMILegalityRules.td` states all 28 P2-P5 families (313 rows) plus
  the P1 cast class `kLegalCastLayoutPatterns` (45 rows), 358 records.
* Adapter: `vmi_rulegen/td_legality.py` groups the records by family, parses
  each row through `FAMILY_SPECS` / `CAST_LEGAL_SPEC`, and byte-compares the
  canonical fields with `coverage/legality-rows.pinned.json` (313) and
  `coverage/hand-rows.pinned.json` (45). Commands: `--gen-td-legality [out]`
  and `--check-td-legality`.
* `legality.py` gains `CAST_LEGAL_SPEC` / `TD_LEGALITY_SPECS` (the cast class
  stays out of `FAMILY_SPECS`; its artifact is still the Gen A body).

## Evidence

* `--check-td-legality` -> OK, `matched=313/313` and `castMatched=45/45`.
  `--gen-td-legality` renders 358 lines, one per row.
* Not self-certifying: a scratch TD dir with one token mutated to `bits<8>()`
  exits 1 (`kPreferredCastLayoutPatterns[0] ... TD fields ((8,),...) != pinned`);
  dropping the last row of a family exits 1 with `matched=312`; tampering the
  pinned legality manifest to `[8]` exits 1 with `matched=312`.
* Products unchanged: `VMIRuleTable.gen.inc` md5
  `9501f92ff4c914de2db184ac57efd927`, `VMIRuleMemTable.gen.inc`
  `284e86f3289220e6f9e3938e63283c5c`; no file under `lib/` or `tools/ptoas/`
  changed, so every runtime gate is the pre-change baseline.

## Gate numbers

* `--check-td-rule-table` 118/118; `--check-td-mem-table` 69/69;
  `--check-cpp-rule-table` in sync; `--check-drift` legalRows=45 hand=45
  rows=313 families=28 mismatches=0; `--check-candidates` candidates=62
  ties=0; `--check-dispatch` 13/269.
* shadow-run 288/288 bound, 95/95 cases, L1=L2=L3=1.0; shadow-rule-emit
  36/36 modules, 103/103 functions; shadow-byte-diff 380/380 identical,
  deterministic.
* `llvm-lit -s -j 32 test/lit/vmi_new` 617 discovered / 565 passed / 52 failed;
  `llvm-lit -s -j 16 test/lit/vpto` 630 discovered / 629 passed / 1 failed
  (`vmi_f4x2_to_bf16x2_vcvt_llvm.pto`); identical to the pre-change baseline
  because no product or test file changed.
* Compliance `check_changed_code.py --base HEAD` 0 errors / 0 warnings;
  unittest 17/17.

## What is still Python

`_LEGALITY_ROW_DATA` remains the runtime source `LEGALITY_ROWS` is built from,
so the generator still emits every legality include from it; the TD rows are a
verified parallel source (a bypass) until the switch batch. `S1_RULES` and
`MEMORY_RULES` are still the executable-table and interpreter source.

## Remaining

1. Generator switch: build `LEGALITY_ROWS` from the TD rows, then point
   `--emit-cpp-rule-table` / `--emit-cpp-mem-table` at the TD projection and
   retire `_LEGALITY_ROW_DATA` / `S1_RULES` / `MEMORY_RULES`.
2. The 33 TD-only VMIEmitRule names are the cast-legality derivation rules
   (legal/identity/negative for fptosi/sitofp/truncf/trunci/extsi/extui), not
   dead names; they can retire only after Gen A's cast legality body switches
   from `build_legal_rows()` to the explicit TD rows.
3. Gen A promotion: give the 86 VMIRuleTableEntry records emit/handRows and
   resolve the extui/extsi twin-probe collision.
4. Variant emits: the `VA_*` axis records still carry id+guard only (item 5).
