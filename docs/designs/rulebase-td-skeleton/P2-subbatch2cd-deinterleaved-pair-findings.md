<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P2 sub-batch 2c+2d: deinterleaved load/store pair findings

> Status: **landed and measured**.  The two direct deinterleaved forms of the
> dense memory ops are migrated to the rulebase in one change: the
> `pto.vmi.load` direct deinterleaved d2/d4 form (L3, `vldsx2
> dist = "DINTLV_B*"` plus `vdintlv` for d4) and the `pto.vmi.store` direct
> deinterleaved d2 form (S2, `vstsx2 dist = "INTLV_B*"`).  The memory rule
> rows `R_LOAD_D2`/`R_LOAD_D4`/`R_STORE_D2`, the shared
> `lowerDeinterleavedLoadParts` / `lowerDeinterleavedStoreParts` procedures,
> the silent load read-safety gate, the C++ drive patterns and a small layout
> factor-wildcard extension are landed, every hand-written deinterleaved branch
> is deleted, and every replayed RUN argv is byte-identical to the pre-deletion
> build, rejection paths included.  The templates are
> [P2-subbatch2a-load-lane-stride-findings.md](P2-subbatch2a-load-lane-stride-findings.md)
> and
> [P2-subbatch2b-store-lane-stride-findings.md](P2-subbatch2b-store-lane-stride-findings.md);
> the P2 scope plan is
> [P2-memory-inventory-and-charter.md](P2-memory-inventory-and-charter.md).

## 1. Authoritative tree and change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `8ff1ccfd0` (the 2b commit).
- Pre-deletion oracle: the `8ff1ccfd0` build of `pto-test-opt` (md5
  `f0b0d5dc8c6ff1f216e70318c61cdf76`) and of the Python-embedded compiler
  `libPTOASCompiler.so` (md5 `995f21cfa32993e662dc74c0e88dcd50`), both
  captured before the edits.  Post-change binaries: `pto-test-opt`
  `6f7cd4f9865b9cd8647f91341e326aeb`, `libPTOASCompiler.so`
  `2dfd2be76b6faea5cf2e3c853866759c`.
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- `R_LOAD_D2`,
    `R_LOAD_D4`, `R_STORE_D2` `MemRule` rows, `fact_load_deinterleaved_dintlv_dist`,
    `fact_store_deinterleaved_intlv_dist`, and the trailing-`*` factor
    wildcard in `layout_pattern_matches`.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the factor wildcard
    in `layoutPatternMatches`, the `lowerDeinterleavedLoadParts` /
    `lowerDeinterleavedStoreParts` forward declarations, the
    `OneToNVMIRuleLoadDeinterleavedOpPattern` and
    `OneToNVMIRuleStoreDeinterleavedOpPattern` drive patterns.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOMemoryInternals.cpp` -- the silent
    `verifyFullOrSafeReadVRegChunksSilent` read-safety gate and the nullable
    `applyLoadSafetyPolicy` rewriter.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals1.cpp` -- the shared
    `lowerDeinterleaved2LoadParts` / `materializeDeinterleaved4LoadGroup` /
    `lowerDeinterleaved4LoadParts` / `lowerDeinterleavedLoadParts`
    procedures; the hand-written deinterleaved branch is deleted.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals2.cpp` -- the shared
    `emitDeinterleavedStoreParts` / `lowerDeinterleavedStoreParts`
    procedures; the hand-written deinterleaved branch is deleted.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the two
    rule pattern registrations.

## 2. Form inventory (measured at 8ff1ccfd0)

**Frozen corpus** = the 147-case golden bind IR
(`shadow/golden/*/bind.*`), the set the shadow L3 diff replays.  Parsed
`pto.vmi.load` result / `pto.vmi.store` value layouts:

| op | form | frozen occ | element widths | physical parts |
|---|---|---:|---|---|
| `pto.vmi.load` | L3 deinterleaved d2 | **6** | f16 x3, f32 x3 | 2, 4 |
| `pto.vmi.load` | L3 deinterleaved d4 | 0 | -- | -- |
| `pto.vmi.store` | S2 deinterleaved d2 | **14** | f32 x12, bf16x2 x2 | 2, 4 |
| `pto.vmi.store` | deinterleaved d4 (S2-ineligible) | 1 | f32 | 4 |

The 2a/2b charter's store count of 15 is the whole deinterleaved layout
population; **S2 covers only the d2 anchor** (`getStoreLayoutFact` factor 2),
so one d4 store stays on the residual contiguous path.

**Load L3 axes** (deleted `lowerDirectDeinterleaved`, P1:467-500@8ff1ccfd0):

| # | axis | source | effect |
|---|---|---|---|
| A1 | result layout `deinterleaved` | `VMILayoutAttr::isDeinterleaved` | L3 membership |
| A2 | factor `d2`/`d4` | `getFactor()` | selects `lowerDeinterleaved2` vs `lowerDeinterleaved4` |
| A3 | `noWiderThanContiguous` | `hasNoWiderFootprintThanContiguous` | plan gate; false falls to contiguous |
| A4 | element width 8/16/32 | `getX2MemoryDistToken(elem,"DINTLV")` | `DINTLV_B8/16/32` |
| A5 | LoadX2 address legality | `isDirectMemoryDistAddressLegal(...,LoadX2,dist)` | illegal falls to contiguous |
| A6 | factor arity | `resultTypes.size() % factor` | invalid falls to contiguous |
| A7 | read safety / load policy | `verifyFullOrSafeReadVRegChunks` (G04/G06) | plan gate; Error rejects, Warn/Policy accepts with a diagnostic |

**Store S2 axes** (deleted `tryLowerDeinterleavedStore`, P2:751-787@8ff1ccfd0):

| # | axis | source | effect |
|---|---|---|---|
| B1 | `getStoreLayoutFact` `deinterleaved` `factor == 2` | `VMILayoutSupport::getStoreLayoutFact` | S2 membership (unit stride only) |
| B2 | `fullPhysicalChunks` | `checkFullDataPhysicalChunks` in the plan | gate |
| B3 | `noWiderThanContiguous` | plan | gate |
| B4 | element width 8/16/32 | `getX2MemoryDistToken(elem,"INTLV")` | `INTLV_B8/16/32` |
| B5 | StoreX2 address legality | `isDirectMemoryDistAddressLegal(...,StoreX2,dist)` | illegal falls to contiguous |
| B6 | even physical arity | `valueParts.size() % 2 == 0` | odd falls to contiguous |

Both forms have **no variant key**: every axis is either a static layout key or a
procedure input/guard, so 2c and 2d each need one rule (load: two, one per
factor) and no option-key schema extension.

## 3. Sub-batch selection and order

**2d (store S2) was implemented first** because its physical plan had already
been split into the shared silent `buildStorePhysicalPlan` by sub-batch 2b, so
the rule pattern only had to reuse that gate and call the extracted procedure.
**2c (load L3) followed** because the residual builds the read-safety half of
its load plan before the deinterleaved branch, so the migration additionally
needed a silent read-safety gate that preserves the `load-safety=warn|policy`
over-read diagnostic.  Both landed in the same change because they share the
factor-wildcard vocabulary and the same dist contracts; working store-first kept
each step independently buildable and testable.

## 4. Rule, plan and fact

```text
{"R_LOAD_D2",  VMIRuleOpClass::Load,  "d2*", "LoadDeinterleaved"},
{"R_LOAD_D4",  VMIRuleOpClass::Load,  "d4*", "LoadDeinterleaved"},
{"R_STORE_D2", VMIRuleOpClass::Store, "d2*", "StoreDeinterleaved"},
```

- **Plan**: one `call:LoadDeinterleaved` / `call:StoreDeinterleaved` step.
  The shadow trace prints
  `[VMI-RE] ... rule=R_LOAD_D2 ... op=call part=LoadDeinterleaved` (likewise
  `R_LOAD_D4`, `R_STORE_D2`).
- **Fact**: `fact_load_deinterleaved_dintlv_dist` mirrors
  `getX2MemoryDistToken(elem,"DINTLV")` (MaskInt:1290);
  `fact_store_deinterleaved_intlv_dist` mirrors the `INTLV` token.  The C++
  guards are the factor/arity/address gates plus the read-safety gate.
- **Layout factor wildcard (schema extension).**  The hand-written load branch
  keyed on `isDeinterleaved()` + factor and never read the lane stride, so a
  rule keyed on the unit-stride `d2` token would leave a hand-written
  `d2ls{N}` load behind.  A trailing `*` was added to both matchers
  (`s1_rulebase.layout_pattern_matches` and
  `VMIRuleEmitter.layoutPatternMatches`): `d2*` matches `d2` and every
  `d2ls{N}`, and `d4*` the `d4` family.  No existing cast rule uses a
  trailing `*`, so the extension is additive; the lane stride stays a
  procedure input read from the bound layout, exactly like the deleted code.
- **Procedure**: `lowerDeinterleavedLoadParts` (VMIToVPTOPatternInternals1.cpp)
  and `lowerDeinterleavedStoreParts` (VMIToVPTOPatternInternals2.cpp) are the
  byte-for-byte extractions of the deleted branches, now shared by the rule
  pattern and the residual.  The drive patterns are thin adapters over them,
  respecting the design 8.3 declaration/procedure boundary.

## 5. The silent load read-safety split

The residual's `matchAndRewrite` runs `lowerBoundedBlock` (a no-op for a
deinterleaved result: `getVMIContiguousLoadBlockCount` returns 0 for a
non-contiguous layout), then `buildPhysicalPlan` (`verifyFullOrSafeReadVRegChunks`
**then** the contiguous footprint comparison), then the deinterleaved branch.
The rule pattern must reproduce both plan halves without becoming a second
diagnostic source:

- The **footprint half** (`getConvertedVRegTypesWithLayout` +
  `hasNoWiderFootprintThanContiguous`) is silent, and the rule evaluates it
  first.  A failed/false comparison declines before the read-safety half can
  emit, so a later residual retry reproduces the original ordering.
- The **read-safety half** uses the new
  `verifyFullOrSafeReadVRegChunksSilent`: the same decision as the diagnostic
  `verifyFullOrSafeReadVRegChunks`, but an `Error` rejection returns failure
  without `notifyMatchFailure`, so the residual stays the sole diagnostic
  source.  A `Warn`/`Policy` acceptance still emits the exact over-read
  warning/remark, so an accepted rule path keeps its diagnostic exactly once.
  `applyLoadSafetyPolicy` now takes a nullable rewriter; the diagnostic caller
  passes `&rewriter`, the silent caller `nullptr`.

The rule also pre-checks the dist token, LoadX2 address legality and factor
arity before the safety half so a decline there cannot have emitted a warning
first.  The 2c rule pattern additionally guards `isDeinterleaved()` right after
`findMemoryRule` (which returns the first Load rule for the token, possibly the
2a lane-stride row) and the 2d pattern likewise guards `isDeinterleaved()`,
so neither rule pattern touches a shape outside its own form.

## 6. Deleted hand-written branches

| deleted symbol | anchor @8ff1ccfd0 | replaced by |
|---|---|---|
| `OneToNVMILoadOpPattern::lowerDeinterleaved2` | P1:245-279 | `lowerDeinterleaved2LoadParts` |
| `OneToNVMILoadOpPattern::materializeDeinterleaved4LoadGroup` | P1:281-310 | free `materializeDeinterleaved4LoadGroup` |
| `OneToNVMILoadOpPattern::lowerDeinterleaved4` | P1:312-344 | `lowerDeinterleaved4LoadParts` |
| `OneToNVMILoadOpPattern::lowerDirectDeinterleaved` | P1:467-500 | `OneToNVMIRuleLoadDeinterleavedOpPattern` -> `R_LOAD_D2/D4` |
| `OneToNVMIStoreOpPattern::emitDeinterleavedStore` | P2:714-749 | `emitDeinterleavedStoreParts` |
| `OneToNVMIStoreOpPattern::tryLowerDeinterleavedStore` | P2:751-787 | `OneToNVMIRuleStoreDeinterleavedOpPattern` -> `R_STORE_D2` |

The residual `OneToNVMILoadOpPattern` keeps L2 (bounded block) and L4
(contiguous aligned/unaligned) and is deliberately silent about the
deinterleaved key; the residual `OneToNVMIStoreOpPattern` keeps S3 (contiguous)
and the S2-ineligible d4 layout.  Both remain the diagnostic source for rejected
shapes; the rule patterns decline without a diagnostic and carry
`PatternBenefit(2)`.

## 7. Verification

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new` RUN argv (617 cases / 780 runs), oracle vs new | **779/780 identical** (rc+stdout+stderr); the sole delta is the pre-existing, run-to-run nondeterministic count of the `pto.vmi.vcadd`/`vcmax` diagnostics in `vmi_reduction_element_types.pto` (proved 1..4 errors with **both** builds, load/store-unrelated) |
| synthetic probes | `p_load_d2_f32`, `p_load_d4_f32`, `p_store_d2_f32` | **byte-identical**, rc 0, `R_LOAD_D2`/`R_LOAD_D4`/`R_STORE_D2` status=hit |
| synthetic rejection | `p_load_d4_f16` (`noWider` fails -> residual), `p_load_d2_rej_addr`, `p_store_d2_rej_addr` (dynamic offset -> contiguous), `p_store_d4_f32` (S2-ineligible -> contiguous) | **byte-identical** including rc 1 / stderr |
| per-rule coverage | rule trace over the 147-case frozen corpus | `R_LOAD_D2` **6/6** frozen deinterleaved loads, `R_STORE_D2` **14/14** frozen d2 stores; d4 store 0 (contiguous) |
| generated tables | `--check-cpp-rule-table` | **in sync** (cast + memory) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| shadow S1 | `--shadow-run` | bound 288/288, emittable 288/288, cases 95/95, L1/L2/L3 1.0 |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103 |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | entries=38, **380/380** identical, deterministic |
| handwritten emit | `--check-no-handwritten-emit --phase P4` | scopeOps=10, **H_op=0** |
| lit/vmi_new | `llvm-lit -s -j 64 test/lit/vmi_new` | **617 / 565 / 52**; 52-name fail set **name-identical** to the oracle build |
| lit/vpto | `llvm-lit -s -j 32 test/lit/vpto` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=7, **errors=0, warnings=0** |

## 8. H_op / H_sym

| phase | scope ops | H_op | H_sym | residual |
|---|---:|---:|---|---|
| P1 | 9 | 0 | unknown (no registry dump) | none |
| P4 | 10 | 0 | unknown | none |

The **manifest is deliberately not updated**: `pto.vmi.load` and
`pto.vmi.store` are only *partially* migrated, so their forbidden symbols
`OneToNVMILoadOpPattern` / `OneToNVMIStoreOpPattern` must stay registered
for the contiguous and bounded-block forms.  Adding the entries now would raise
`H_op` from 0 to 2 without deleting the symbols, exactly the 2a/2b
partial-migration state (2a section 7).  Coverage and manifest stay consistent.

## 9. Follow-up batching

| sub-batch | form | frozen occ | axes still to model |
|---|---|---:|---|
| 2e | dense contiguous aligned/unaligned (L4/S3) | 55 / 10 | `G04` load-safety variant key, `G06` alignment, `G07` block count, `G08` footprint, `G09` dist tokens |
| 2f | bounded block / scalar BRC (L2) | small | block count, load-safety, single-lane arity |
| 3 | masked_load / gather / expand_load | 0 / 0 / 0 | static/all-active mask facts |

Suggested order unchanged: **2e**, then **2f**.  Migrating L4/S3 is the
prerequisite for the `pto.vmi.load` / `pto.vmi.store` manifest entries.  A
memory legality manifest over the `VMILayoutSupport` memory queries and a
Python-side memory shadow scope remain open (sub-batch 1 section 6).

## 10. Open items

- The Python memory shadow scope (interp/`shadow.py`) is still cast-only, so
  this migration is evidenced by whole-module A/B plus synthetic probes, exactly
  as sub-batches 1, 2a and 2b.
- The `ptoas` CLI runs the compiler through the Python-embedded
  `libPTOASCompiler.so`; that artifact must be rebuilt alongside
  `pto-test-opt` for the `ptoas` RUN argv to exercise the migration.
- The pinned `docs/designs/rulebase-td-skeleton/VMICommon.td` /
  `VMICastConvertRules.td` skeleton is still not updated by the executable-rule
  additions; the source of truth remains `s1_rulebase.MEMORY_RULES`
  (sub-batch 1 open item 5).
