<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# P8-R4 batch 10 findings: the generator runs on TD and Python keeps only procedures (round 6, items 3-4)

Branch feature/vmi-layout-solver-cost-rework; parent commit 60f32db57.

Items 3 and 4 landed in one commit: the generator switch makes the runtime
tables dead, and the deletion's byte-identity is exactly the regeneration the
switch performs.

## Landed

* **The product emit path is TD.**  `td_table.render_cpp_table` /
  `render_cpp_memory_table` render the whole `VMIRuleTable.gen.inc` /
  `VMIRuleMemTable.gen.inc` from the records (the header bytes are frozen
  verbatim from the pre-switch generator so the artifacts stay byte-identical).
  `--emit-cpp-rule-table` and `--check-cpp-rule-table` use them.
* **Gen A reads its legality families from TD.**  `td_legality.legality_families`
  builds the 28 `LegalityFamily` records from the `VMILegalityRow` records
  through the shared FamilySpec parser.  `--gen-legality`, `--gen-solver` and
  `--check-drift` use it.  The artifact-name / switched-family maps moved from
  `s1_rulebase.py` to `legality.py` as generator configuration.
* **The shadow matcher reads TD-projected rules.**  `td_table.build_rules`
  projects each executable record onto the interpreter's `Rule` model;
  `s1_rulebase.set_match_rules` installs them and `match_rule` reads the
  registry, failing loudly when a driver forgets to install.  The three shadow
  drivers install them before they bind.
* **The Python rule data is deleted.**  `S1_RULES` (118), `MEMORY_RULES` (69),
  `MemRule`, `match_memory_rule`, `_LEGALITY_ROW_DATA` (28 families / 313
  rows), `LEGALITY_ROWS`, the C++ table renderers, their headers and the two
  dead variant constants are gone; `s1_rulebase.py` drops from 3189 to ~1450
  lines and keeps only the rule model, the facts and the matcher.  Python here is
  procedures and tools only (`README.md`).
* **Tests.**  `test_two_level_class` takes the executable ids from
  `td_table.covered_rule_ids` and adds a `build_rules` projection case
  (44 total).

## Byte-identity evidence

`--emit-cpp-rule-table` and `--gen-solver` were re-run after the switch and
left `git status --short -- lib/` empty.  Unchanged md5s:

```text
9501f92ff4c914de2db184ac57efd927  lib/PTO/Transforms/VMIToVPTO/VMIRuleTable.gen.inc
284e86f3289220e6f9e3938e63283c5c  lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc
badfac109670038ae76c75a21046296b  lib/PTO/Transforms/VMI/VMIRuleSolver.gen.inc
7451132a38707e3ab3dad328e47831f3  lib/PTO/Transforms/VMI/VMIRuleSolverCosts.gen.inc
```

The TD-projected `Rule` objects were compared field-by-field (op, width pair,
layout key, packed class, guard, variant ids/guards, width relation, group-slot
axis) against the retired `S1_RULES`: 118/118, zero mismatches.

## Gate numbers (tblgen 19.1.7)

```text
--check-td-rule-table   118/118          --check-td-mem-table   69/69
--check-td-legality     313/313 + 45/45  --check-cpp-rule-table in sync
--check-drift           legalRows=45 handLegalRows=45 costRules=3 mismatches=0
--check-candidates      candidates=127 staticDuplicateKeys=0 probeTies=0 probes=1097
--check-dispatch        13 rules / 269 probes
--hand-rows             phaseMismatches=0 / coverageReady=true
--check-coverage        forwardRows=87 reverseRules=127 phaseMismatches=0
--shadow-run            288/288 bound, 288/288 emittable, 95/95 cases, L1=L2=L3=1.0
--shadow-rule-emit      36/36 modules byte-identical, 103/103 functions
--shadow-byte-diff      380/380 identical, deterministic=True
lit/vmi_new             617 discovered / 565 pass / 52 fail (unchanged baseline)
lit/vpto                630 discovered / 629 pass / 1 fail
                        (vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto)
unittest                44/44
compliance              0 errors / 0 warnings (--base HEAD)
```

The lit suites were run with the worktree build's `pto-test-opt` via the
generated `test/lit/lit.site.cfg.py`.  No file under `test/`, `lib/`,
`include/` or `tools/ptoas/` changed, so the failing sets are the pre-change
baseline by construction; only the counts are quoted here.

## Notes / remaining

* `defset` is a reserved TableGen statement keyword, so the batch-8 set
  discriminator is spelled `tableSet`.
* The frozen product header still reads "from this module's S1_RULES /
  MEMORY_RULES".  Rewording it is a product-byte change and belongs to a later
  product-changing batch, not this lossless switch.
* No file under `lib/`, `include/`, `tools/ptoas/` or `test/` changed, so the
  lit baselines are unchanged by construction; the shadow gates above were run
  against the worktree build.
