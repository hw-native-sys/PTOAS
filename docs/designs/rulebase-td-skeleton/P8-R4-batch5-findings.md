<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# P8-R4 batch 5 findings: the two-level packed-class / layout-key model (round 5, item 1)

Branch feature/vmi-layout-solver-cost-rework; parent commit 0edfcb4de.

## Landed

* **Two-level packed class.** `sources._build_rule` now emits both
  `packedClass` (the coarse coverage class from `shape.packedClass`, used to
  expand the cell domain in `domains.rule_cells`) and `keyPackedClass` (the
  fine executable emitter key: `rulePackedClass` when the record states one,
  else the coverage class).  `domains.rule_cover_key` and
  `domains.rule_matches_probe`/`checks._rule_probes` use the key class through
  the new `key_packed_class`/`expand_key_class` helpers.  A stated key class is
  taken literally even when `domains.compat` rejects the spelling (extf 16->32
  is `Float` for f16->f32), so a rule still matches its own probe while the
  coarse coverage class keeps one `Any` row usable for the whole manifest row.
* **Deinterleaved lane stride.** `sources._canon_anonymous` keeps `DLS<f,s>`
  as `dls(f,s)` instead of collapsing it to `d(f)`, so the four
  `R_*_D{2,4}LS{2,4}_*` records stop colliding with the unit-stride rows.
* **Layout atom expansion.** `domains.expand_layout_atom` expands the
  executable `gs*` wildcard to every pinned `gs(...)` anchor and keeps a
  `dls(f,s)` atom literal (the pinned atom set has no dls row).
* **Tests.** `tests/test_two_level_class.py` adds nine cases: the static key
  follows the emitter key, the coverage class still expands the cell domain, a
  stated key class is literal while `compat` rejects it, an undeclared key
  class falls back to coverage, two key classes do not tie, `_build_rule`
  splits the axes, `gs*` expands to the pinned gs atoms, `dls` stays literal
  and canon keeps the lane stride.  unittest 28 -> 37.

## Byte-identity evidence

```text
9501f92ff4c914de2db184ac57efd927  lib/PTO/Transforms/VMIToVPTO/VMIRuleTable.gen.inc
284e86f3289220e6f9e3938e63283c5c  lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc
badfac109670038ae76c75a21046296b  lib/PTO/Transforms/VMI/VMIRuleSolver.gen.inc
7451132a38707e3ab3dad328e47831f3  lib/PTO/Transforms/VMI/VMIRuleSolverCosts.gen.inc
```

No file under `lib/`, `include/`, `tools/ptoas/` or `test/` changed; the only
changed files are the three `tools/vmi-rulegen/vmi_rulegen` modules, the new
test, this note and the README.

## Gate numbers (tblgen 19.1.7)

```text
--check-td-rule-table   118/118          --check-td-mem-table   69/69
--check-td-legality     313/313 + 45/45  --check-cpp-rule-table in sync
--check-drift           legalRows=45 handLegalRows=45 costRules=3 mismatches=0
--check-candidates      candidates=62 staticDuplicateKeys=0 probeTies=0 probes=277
--check-dispatch        13 rules / 269 probes
--hand-rows             phaseMismatches=0 / coverageReady=true
--check-coverage        forwardRows=87 reverseRules=62 phaseMismatches=0
unittest                37/37
compliance              0 errors / 0 warnings (--base HEAD)
```

The probe count moved 278 -> 277 because the key class is now the literal
emitter key rather than a re-expanded coverage class; `probeTies` stays 0 and
no judgement was relaxed (the corrected probe set is the emitter-key query
set).  The 86 `VMIRuleTableEntry` records are still a bypass `load_rules()`
does not read, so this batch changes the solver model but no product.

## Remaining (round 5 items 2-5)

1. Promote the 86 `VMIRuleTableEntry` records to `VMIEmitRule` with
   shape/kind/priority/handRows, then re-run until
   `staticDuplicateKeys=0` / `probeTies=0` / `phaseMismatches=0` and forward
   coverage is restored.
2. Retire only the TD-only rules whose coverage the promoted records take
   over; keep `legal:151` (`R_XF_16_16_C_C`) and `legal:156`
   (`R_XF_8_16_D2_D4`) in a reasoned allow-list until the executable table
   grows those rows in a product-changing batch.
3. Add `tableIndex`/`defset` ordering metadata so `--emit-cpp-rule-table` /
   `--gen-solver` render the TD records in `S1_RULES` order.
4. Switch the generator to TD and delete `S1_RULES` / `MEMORY_RULES` /
   `_LEGALITY_ROW_DATA`; document that Python is procedures and tools only.
