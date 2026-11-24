<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# closure-f: zero-consumer / cross-layer TD field scan

Input to Step 1.3 of the rulebase-td rework.  This change removes the one
cross-layer field it finds (`VMIEmitRule.unified`) and records the rest for a
later disposition batch; **no other field is modified here**.

## Method

The scan reuses the G1 consumer method exactly
(`vmi_rulegen/process_gates.py`): a field is "consumed" when it is projected by a
pto-tblgen emitter, or when a runtime/checker source reads it by an accessor
token (`->field`, `.field`, `"field"`).  Sources scanned:

* generator projection: `tools/pto-tblgen/VMIRuleTableEmitter.cpp` (VMIEmitRule)
  and `VMIRuleMemTableEmitter.cpp` (VMIMemoryRule);
* runtime: `lib/PTO/Transforms/VMIToVPTO/*.cpp` and `tools/pto-tblgen/*.cpp`;
* checker: `tools/vmi-rulegen/vmi_rulegen/*.py`.

The field universe is every key in `declared` for each rule record in
`emission-inventory.json` (TableGen dump includes inherited defaults, so all 34
VMIEmitRule and 5 VMIMemoryRule fields are covered).  The scan is a prefilter:
it cannot see a field read through a differently named struct member, and it can
over-match an unrelated local or comment (noted below).

## Cross-layer residue (Layer-1)

| field | records | projection | runtime | checker | disposition |
|---|---|---|---|---|---|
| `VMIEmitRule.unified` | 127 | none | none | none (see note) | **removed by this change** |

Evidence before removal: the field was declared only at
`lib/PTO/Transforms/VMI/rules/VMICommon.td:570` and assigned only in
`VMICastConvertRules.td:107` and `:364` (`pto.vmi.vcvt`); it is absent from
`projection_fields()`; no `getValueAs*("unified")` exists in any pto-tblgen
emitter; and no runtime accessor reads it.  The checker "hit" is a false
positive: `emission.py:84` uses the literal `"unified"` as the VMIOps.td
*section label*, not as a field read.

No other TD rule field references Layer-1.  A case-sensitive scan of
`lib/PTO/Transforms/VMI/rules/*.td` for `unified` now finds only the scope
comment at `VMICommon.td:37` (`"The unified->legacy Layer 1 is upstream
dialect lowering..."`), which documents the boundary rather than carrying it.

## Zero-consumer fields (no projection, no runtime or checker accessor)

Each field is present on all 127 VMIEmitRule records (TableGen default).  They
carry no machine consumer at all and are recorded here for the G6 disposition
batch; none is changed by this change.

| field | records | note |
|---|---|---|
| `absorbsLayout` | 127 | P1 consumer predicate; declared, never read |
| `alternativeOf` | 127 | F16 mutual-exclusion link; declared, never read |
| `consumerContract` | 127 | design doc 6.1 contract; declared, never read |
| `directKind` | 127 | declared, never read |
| `odContractNote` | 127 | declared, never read |
| `physicalDstLayout` | 127 | declared, never read |
| `rejectReason` | 127 | illegal-rule prose; declared, never read |
| `sameLayoutRole` | 127 | declared, never read |

VMIMemoryRule has no zero-consumer field.

## Checker-only fields (no runtime/generator consumer)

Read only by the Python check/gate tooling.  Several are the G1 seed
workarounds already in `isolation-register.json` (emit, emitCount, evidence,
handRows); the rest are positional/derivation inputs, not independent evidence.

| field | family | records | checker use |
|---|---|---|---|
| `emit` | VMIEmitRule | 127 | cost/coverage projection (seed workaround) |
| `emitCount` | VMIEmitRule | 127 | cost formula (seed workaround) |
| `evidence` | VMIEmitRule | 127 | provenance list (seed workaround) |
| `handRows` | VMIEmitRule | 127 | positional coverage anchors (seed workaround) |
| `phase` | VMIEmitRule | 127 | derived phase bookkeeping |
| `intrinsicCost` | VMIEmitRule | 127 | `gen_solver.cost_declarations_from_td` vs carrier |
| `preferencePenalty` | VMIEmitRule | 127 | solver cost carrier |
| `prohibitions` | VMIEmitRule | 127 | negative-rule probes |
| `ruleKind` | VMIEmitRule | 127 | candidate rank assertion |
| `solverVisible` | VMIEmitRule | 127 | solver visibility filter |
| `guard` | VMIMemoryRule | 69 | matcher guard text; not rendered into the table |

## Artifact md5 delta of the removal

Generated products (`.gen.inc`) are **byte-identical** (32 files, md5 list
unchanged) because `unified` was projected nowhere.  The process ledgers change
as follows; every change is the removal of the 127 `FIELD:*.unified` items plus
the mechanical re-numbering of index-based ids and line anchors.

| artifact | before | after |
|---|---|---|
| emission-inventory.json | `997591f77ed0f58cfbfb68c883ea2ef7` | `8cb19ecd75e0d7a657fdeaa566093e0d` |
| evidence-classification.json | `7cf5406570cd6407f4cfd3a0ac95e1ff` | `53c5eb8b1eb06dd78a83a6a986281a2d` |
| isolation-register.json | `eca686a7014a98ad7893fd860ab633b3` | `00ccce2de877415d295f7952349b57c1` |
| requirements.json | `9457191e404e334aa449d848d0e17b99` | `caf8edf966b65c948788dc5272aa796d` |
| design-gaps.json | `cd61294af2c66f274257c92819629b0e` | `c7f80e29c076c8f25423b5055f3459c2` |
| inventory-gaps.json | `c7f31d7181a3f4c18ab5575908811a5f` | unchanged |
| decisions.json | `178e8a7b7ccfb52361faf11b35f31f12` | unchanged |
| VMICommon.td | `5968b30883acbe9422d75e85f51c1a5f` | `3f68990572aa57e4e0d1764111c989c4` |
| VMICastConvertRules.td | `e0b2a8c1e6d7c238fa557a110b4e2dc1` | `82d773fa1a5aaea0138a195d0acad1c4` |

Scope of the ledger delta: `detail` 2610 -> 2483 (-127, exactly the removed
items); `gap` 3270, `requirement` 7 and `workaround` 508 unchanged; isolation
3122 -> 2995 (-127); design-gaps 3271 unchanged.  In the inventory, 127 rules
lose the `unified` key from `declared`/`projection.unprojected`; 126 cast rules
additionally have their `sourceAnchor` shift by 1-2 lines because the two
deleted `let unified` lines are line anchors for later records.  No handler,
branch, diagnostic, test or emitted-sequence fact changes (`ops`, `handlers`,
`diagnostics`, `unresolved`, `counts`, `coverage` and `meta` are all equal).
