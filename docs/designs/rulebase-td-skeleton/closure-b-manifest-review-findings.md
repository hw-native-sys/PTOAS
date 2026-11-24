<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the License).
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN AS IS BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Closure (b): pinned-manifest review -- keep only the oracles a test cannot replace

> Authority tree: .work/upstream-port/workspaces/port-upgrade-recon
> Branch: feature/vmi-layout-solver-cost-rework.
> Scope: gap-document item (b).  Python-data change only; no compiler or
> generated-product change.

## Conclusion

Each retained manifest is an independent oracle, so a test that re-derived its
content from the same TableGen records or cast table would be self-certifying.
The manifests stay; what changed is that their checks are now also consumed by
the unit suite, and two redundant/expired field groups were deleted.

## Per-manifest disposition

### coverage/hand-rows.pinned.json -- retained

* Why it cannot be replaced by a test: it is the row-identity oracle frozen
  from the pinned `VMILayoutSupportCastTables.inc` at commit `30ade73a3`.
  `--hand-rows` and `--check-coverage` compare it against the current TableGen
  records; a test that rebuilt the rows from the same records would only
  certify the code against itself.
* Deleted fields: `castTableArtifact` (a redundant copy of the artifact path),
  `phaseRule` and `rowOpsRule` (prose already documented by the schema and
  design doc; the checker never read them).
* Retained: `schema`, `commit`, `coverageReady`, `tableOps`, `rows`, `note`.

### coverage/legality-rows.pinned.json -- retained unchanged

* Why it cannot be replaced by a test: it freezes the 28 families / 313 rows
  from the hand-written cast tables at commit `09efc489b`.  `--check-td-legality`
  compares the TD legality records against it; deriving the expectation from
  those same records would be circular.
* It already carries only oracle data (`schema`, `commit`, `families`); no
  field was removed.

### coverage/migration-manifest.json -- retained, expired fields removed

* Why it cannot be replaced by a test: `scope[]` maps each migrated op to its
  owner translation unit and the forbidden hand-written emit symbols.  A test
  cannot invent that policy mapping; it can only assert the invariants.
* Deleted fields: `commit` (the long-gone `30ade73a3` baseline) and the stale
  description sentence that claimed no op was migrated at P0.  The replacement
  text states the current criterion.
* Retained: `schema`, `description`, `scope`, `excluded`.

### coverage/hand-rows.schema.json -- retained

* The draft-07 contract for `--hand-rows`.  `phaseRule` and `rowOpsRule` are no
  longer required manifest keys but stay as optional documented properties.

## What was converted to tests

`tests/test_manifests.py` now runs the shipped checks against the real files:
`check_hand_rows` + `check_coverage` on the hand-rows oracle, the structure and
uniqueness of the migration scope plus `check_no_handwritten_emit` for P5, and
the shape of the legality oracle.  `tests/test_checks.py` already pins the
candidate gate on the real executable table and `tests/test_td_legality.py`
already covers the legality comparison, including tamper cases.

## Evidence

* unittest: 40 tests OK (35 before this batch).
* CLI: td-legality 313/313 + 45/45; candidates 127 / 0 ties / 0 dup; dispatch
  13/269; hand-rows coverageReady=true phaseMismatches=0; coverage
  forwardRows=87 reverseRules=127; no-handwritten-emit P5 scopeOps=79.
* lit and generated products are unchanged: this batch touches only Python and
  JSON under tools/vmi-rulegen.
