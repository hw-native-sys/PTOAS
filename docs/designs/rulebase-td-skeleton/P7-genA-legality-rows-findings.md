<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI rulebase P7 Gen A: the P2-P5 legality-row record model and the full switch

> Status: every P2-P5 legality carrier is switched. 27 hand-written static
> arrays (312 rows) now include a generated body whose rows come from the
> runtime-rulebase record model in tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py;
> row identity comes from the frozen manifest
> coverage/legality-rows.pinned.json. --check-drift compares the runtime records
> and each generated/hand table against that independent snapshot. The rebuilt
> libPTOASCompiler.so and pto-test-opt are byte-identical to the pre-change
> build (md5 65bc9bb1e7426b65bd22b293be253fb2 / 5f476e33e87ec302e7dd38784fa07b3b).

## 1. The legality-row record model

P6 section 6 established that the runtime Rule / MemRule records are emission
granularity: they carry no element counts, chunk counts or per-row flags, so
Gen A could not derive the P2-P5 arrays from them. tools/vmi-rulegen/vmi_rulegen/legality.py
adds the missing record model:

* a FamilySpec declares one static array as an ordered field schema;
* the field kinds are bits (bits<...>), count (N<...> / anyN()), group
  (G<...> / anyG()), chunk (chunk<...>), layout, mask granularity
  (mb8/mb16/mb32), group block, group memory, enum, bool, int, and a layout_ref
  whose default is another field of the same row (GroupReduce's
  integer16AddResultLayout defaults to resultLayout);
* LegalityRow carries one row's canonical field values plus its source anchor
  (<file>.inc:<line> at the pinned commit);
* the same schema drives parse (pinned .inc to records), render (records to the
  exact C++ aggregate-initializer body) and projection (canonical JSON for
  drift).

The 27 P2-P5 families and 312 rows live in the runtime rulebase as
s1_rulebase.py::LEGALITY_ROW_DATA, so Gen A and the swap share one source, the
same way the P1 cast class reads its pinned TD rules.

## 2. Frozen manifest and the not-self-certifying check

coverage/legality-rows.pinned.json is frozen by
tools/vmi-rulegen --freeze-legality-rows --commit <sha>, which reads each
family's .inc at that commit through git show and parses it independently of the
generator. --check-drift then does three things per family:

1. the runtime records vs the frozen manifest rows (anchors and fields);
2. for a switched family, the generated include bytes vs the tree;
3. for an unswitched family, the worktree hand rows (fields only, because line
   anchors shift as earlier arrays shrink) vs the frozen manifest.

Both negative tests fail closed: appending one byte to a generated include exits
1 ("is stale"); changing one runtime record field exits 1 with the row diff
("runtime records differ from the frozen legality manifest ... row 0: records
(8, 16, 'c()', 'c()') != manifest (16, 16, 'c()', 'c()')").

## 3. Switched families

| family | rows | generated include |
|---|---:|---|
| kPreferredCastLayoutPatterns | 26 | VMIRuleSolverPreferred.gen.inc |
| kPreferredLaneStrideNarrowCastLayoutPatterns | 6 | VMIRuleSolverPreferredLaneStride.gen.inc |
| kHighPriorityCastLayoutPatterns | 10 | VMIRuleSolverHighPriority.gen.inc |
| kLegalMaskGranularityCastLayoutPatterns | 33 | VMIRuleSolverMaskGranularity.gen.inc |
| kVdintlvLayoutPatterns | 5 | VMIRuleSolverVdintlv.gen.inc |
| kVintlvLayoutPatterns | 5 | VMIRuleSolverVintlv.gen.inc |
| kSpineScopedCastLayoutPatterns | 10 | VMIRuleSolverSpineScoped.gen.inc |
| kSpineScopedLegalCastLayoutPatterns | 8 | VMIRuleSolverSpineScopedLegal.gen.inc |
| kEnsureLayoutPatterns | 48 | VMIRuleSolverEnsure.gen.inc |
| kEnsureMaskLayoutPatterns | 24 | VMIRuleSolverEnsureMask.gen.inc |
| kGeneratedMaskStagingPatterns | 4 | VMIRuleSolverMaskStaging.gen.inc |
| kGroupBlockClassPatterns | 9 | VMIRuleSolverGroupBlockClass.gen.inc |
| kGroupReduceLayoutPatterns | 10 | VMIRuleSolverGroupReduce.gen.inc |
| kDenseLoadLayoutPatterns | 5 | VMIRuleSolverDenseLoad.gen.inc |
| kDeinterleaveLoadLayoutPatterns | 1 | VMIRuleSolverDeinterleaveLoad.gen.inc |
| kDenseStoreLayoutPatterns | 8 | VMIRuleSolverDenseStore.gen.inc |
| kDenseMaskedStoreLayoutPatterns | 8 | VMIRuleSolverDenseMaskedStore.gen.inc |
| kDenseMaskedLoadLayoutPatterns | 1 | VMIRuleSolverDenseMaskedLoad.gen.inc |
| kGroupLoadLayoutPatterns | 11 | VMIRuleSolverGroupLoad.gen.inc |
| kGroupSlotMemoryLayoutPatterns | 4 | VMIRuleSolverGroupSlotMemory.gen.inc |
| kGroupStoreLayoutPatterns | 3 | VMIRuleSolverGroupStore.gen.inc |
| kGroupBroadcastLoadLayoutPatterns | 16 | VMIRuleSolverGroupBroadcastLoad.gen.inc |
| kGroupBroadcastLoadDirectPatterns | 10 | VMIRuleSolverGroupBroadcastDirect.gen.inc |
| kVselrLayoutPatterns | 6 | VMIRuleSolverVselr.gen.inc |
| kVexpdifLayoutPatterns | 6 | VMIRuleSolverVexpdif.gen.inc |
| kVdhistLayoutPatterns | 1 | VMIRuleSolverVdhist.gen.inc |
| kGroupBroadcastLayoutPatterns | 34 | VMIRuleSolverGroupBroadcast.gen.inc |

Total: 27 P2-P5 families, 312 rows. The P1 cast class
(kLegalCastLayoutPatterns) keeps its own TD-driven manifest and is not repeated
here.

## 4. Verification at the switch

| gate | command | result |
|---|---|---|
| Gen A emit | --gen-legality | 27 artifacts, switched=27 |
| Gen A drift | --check-drift | families=27 rows=312 switched=27 handWritten=0 mismatches=0; exit 0, exit 1 on a one-byte artifact append and on a one-field record edit |
| Rebuild identity | ninja; md5 | VMILayoutSupport.cpp.o rebuilt (depfile lists every generated include), .so/pto-test-opt md5 unchanged 65bc9bb1... / 5f476e33... |
| Candidates / dispatch | --check-candidates --check-dispatch | 62 / 0 / 278 and 13 / 269 |
| C++ rule table | --check-cpp-rule-table | in sync |
| Coverage P2 | --check-coverage --hand-rows hand-rows.pinned.json --phase P2 | forwardRows=87, reverseRules=62, phaseMismatches=0 |
| Handwritten emit P5 | --check-no-handwritten-emit --phase P5 --registry-dump | scopeOps=79, H_op=2 / H_sym=2 (unchanged pre-existing) |
| Shadow three-level | --shadow-run | 288/288 bound and emittable, 95/95 cases, L1/L2/L3 = 1.0 |
| Shadow rule-emit | --shadow-rule-emit | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103 |
| Shadow byte diff N=10 | --shadow-byte-diff --runs 10 | 38/38 entries, 380/380 identical, deterministic |
| lit vmi_new + vpto | llvm-lit -s -j 16 | 1247 discovered, 1194 passed, 53 failed; vmi_new 52 failures, vpto 1 |
| Compliance | check_changed_code.py --base 09efc489b | checked_files=37, errors=0, warnings=0 |

Because the rebuilt binaries are byte-identical to the pre-change build, every
runtime gate above is necessarily unchanged; the counts are recorded only to
show the measured values stayed at the frozen baseline.

## 5. What stays hand-written

The solver-specific procedures have no row table to generate and stay
hand-written, each for a stated reason:

* getCastIntrinsicRearrangementCost and getMaskGranularityIntrinsicCost are
  price procedures, not row tables; only the typed formula ref and its required
  bindings are data (already generated into VMIRuleSolverCosts.gen.inc).
* getMaskPhysicalCarrierLayout and getMaskPhysicalGranularity derive a carrier
  from a granularity; there is no table.
* the direction-spine peephole membership predicate and the preferred /
  high-priority penalty ordering are solver control flow, not row data. The
  spine row tables themselves are generated now (kSpineScoped*); only the
  "spine-scoped" reachability predicate and the penalty selection stay in
  VMILayoutAssignment / VMILayoutPlanner.
