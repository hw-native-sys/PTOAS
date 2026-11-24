<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P2 sub-batch 2e: dense contiguous load/store findings

> Status: **landed and measured**.  The two dense contiguous unit-stride forms of
> the memory ops are migrated to the rulebase in one change: the `pto.vmi.load`
> contiguous unit-stride form (L4, `pto.vlds` NORM, or the `pto.vldas` +
> `pto.vldus` stateful unaligned stream) and the `pto.vmi.store` contiguous
> unit-stride form (S3, `pto.vsts` + mask, or the `pto.vstas`/`pto.vstus`
> stateful stream).  The memory rule rows `R_LOAD_C`/`R_STORE_C`, the shared
> `lowerContiguousLoadParts` / `lowerDenseContiguousStoreParts` procedures, the
> silent bounded-block and read-safety gates, the two C++ drive patterns and the
> store physical-plan reuse are landed, the two hand-written contiguous branches
> are deleted, and every replayed RUN argv is byte-identical to the pre-deletion
> build, rejection paths included.  The templates are
> [P2-subbatch2a-load-lane-stride-findings.md](P2-subbatch2a-load-lane-stride-findings.md),
> [P2-subbatch2b-store-lane-stride-findings.md](P2-subbatch2b-store-lane-stride-findings.md)
> and
> [P2-subbatch2cd-deinterleaved-pair-findings.md](P2-subbatch2cd-deinterleaved-pair-findings.md);
> the P2 scope plan is
> [P2-memory-inventory-and-charter.md](P2-memory-inventory-and-charter.md).

## 1. Authoritative tree and change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `183b76139` (the 2c+2d commit).
- Pre-deletion oracle: the `183b76139` build of `pto-test-opt` (md5
  `6f7cd4f9865b9cd8647f91341e326aeb`) and of the Python-embedded compiler
  `libPTOASCompiler.so` (md5 `2dfd2be76b6faea5cf2e3c853866759c`), both captured
  before the edits.  Post-change binaries: `pto-test-opt`
  `a27da389eb4c56de3a220a9b6d27b11e`, `libPTOASCompiler.so`
  `ffb34694aa348f979a89d536c2ae125a`.
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- `R_LOAD_C`/`R_STORE_C`
    `MemRule` rows.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the
    `lowerContiguousLoadParts`/`lowerDenseContiguousStoreParts` forward
    declarations and the `OneToNVMIRuleLoadContiguousOpPattern` /
    `OneToNVMIRuleStoreContiguousOpPattern` drive patterns.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOMemoryInternals.cpp` -- the silent
    `loadUsesBoundedBlock` predicate (reuses the existing silent
    `verifyFullOrSafeReadVRegChunksSilent`).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals1.cpp` -- the shared
    `materializeAlignedContiguousLoadParts` /
    `materializeUnalignedContiguousLoadParts` / `emitUnalignedLoadPart` /
    `materializeContiguousLoadParts` / `lowerContiguousLoadParts` procedures;
    the hand-written contiguous branch is deleted.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals2.cpp` -- the shared
    `emitAlignedContiguousStoreParts` / `collectUnalignedStoreValues` /
    `materializeUnalignedStoreBase` / `emitContiguousStoreParts` /
    `lowerDenseContiguousStoreParts` procedures; the hand-written contiguous
    branch is deleted.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the two
    rule pattern registrations.

## 2. Form inventory (measured at 183b76139)

**Frozen corpus** = the golden bind IR
(`shadow/golden/*/bind.*.mlir`), the set the shadow L3 diff replays.  Parsed
`pto.vmi.load` result / `pto.vmi.store` value layouts:

| op | form | frozen occ | element widths |
|---|---|---:|---|
| `pto.vmi.load` | L4 contiguous unit stride | **45** | f16 x10, bf16 x3, f32 x19, f8E4M3FN x5, i32/si32 x2, ui16/ui32 x6 |
| `pto.vmi.store` | S3 contiguous unit stride | **10** | bf16x2 x1, f16 x1, f32 x7, ui32 x1 |

The 45 contiguous-unit loads all hit `R_LOAD_C` (section 7); the five of them
whose `getVMIContiguousLoadBlockCount` is non-zero still select the dense
contiguous form because their effective address is either provably 32-byte
aligned with the load-safety policy accepting the over-read (f16 x2, i32 x1) or
not provably aligned at all (f8 x1), so the residual bounded-block branch never
pre-empts them in this corpus.

**Load L4 axes** (deleted `lowerContiguous`, P1:496-518@183b76139):

| # | axis | source | effect |
|---|---|---|---|
| A1 | result layout `contiguous`, lane stride 1 | `VMILayoutAttr::isContiguous` | L4 membership (key `c`) |
| A2 | load-safety policy (G04) | `VMILoadSafetyPolicy` | `denseOverReadAccepted`: non-Error keeps a multi-block 16/32-bit aligned payload on the contiguous form |
| A3 | contiguous block count (G07) | `getVMIContiguousLoadBlockCount` | bounded-block selection; a bounded read still falls to the residual (sub-batch 2f) |
| A4 | 32B alignment (G06) | `isKnownAddressAligned` | dense-over-read acceptance and NORM address legality |
| A5 | footprint (G08) | `hasNoWiderFootprintThanContiguous` | physical-plan gate |
| A6 | dist token (G09) | `isDirectMemoryDistAddressLegal(..., Load, "NORM")` | aligned `pto.vlds` vs `pto.vldas`+`pto.vldus` |

**Store S3 axes** (deleted `lowerContiguousStoreParts`, P2:715-750@183b76139):

| # | axis | source | effect |
|---|---|---|---|
| B1 | value layout `contiguous`, lane stride 1 | `VMILayoutAttr::isContiguous` | S3 membership (key `c`) |
| B2 | physical plan | shared `buildStorePhysicalPlan` | lanes per part, full-chunk split, footprint comparison |
| B3 | Store address legality | `isDirectMemoryDistAddressLegal(..., Store, "")` | aligned `pto.vsts` + mask vs `pto.vstas`/`pto.vstus` |
| B4 | mask granularity / active lanes | `createAllTrueMaskForVReg` / `createContiguousStoreMask` / `getContiguousActiveDataLanes` | procedure inputs read from the bound type |

Neither form needs a variant key: every axis is either a static layout key or a
procedure input/guard, so one rule per form (plus the existing `load-safety`
option key shared with 2c) covers it.  No new step vocabulary is added either:
the emit is the existing `call` kind with `part = LoadContiguous` /
`StoreContiguous`.

## 3. Sub-batch selection and order

**2e1 (store S3) was implemented first** because its physical plan had already
been split into the shared silent `buildStorePhysicalPlan` by sub-batch 2b, so
the rule pattern only had to reuse that gate and call the extracted procedure.
**2e2 (load L4) followed** because the residual runs two load-specific gates
before the contiguous branch (the bounded-block selection and the read-safety
half of `buildPhysicalPlan`), so the migration additionally needed a silent
bounded-block predicate that preserves the residual's ownership of the
bounded-block / scalar BRC form and the `load-safety=error` rejection.  Both
landed in one change because they share the contiguous `c` key and the
extract-shared-procedure pattern; working store-first kept each step
independently buildable and testable.

## 4. Rule, plan and fact

    {"R_LOAD_C",  VMIRuleOpClass::Load,  "c", "LoadContiguous"},
    {"R_STORE_C", VMIRuleOpClass::Store, "c", "StoreContiguous"},

- **Plan**: one `call:LoadContiguous` / `call:StoreContiguous` step.  The
  shadow trace prints
  `[VMI-RE] ... rule=R_LOAD_C ... op=call part=LoadContiguous` (likewise
  `R_STORE_C`).
- **Fact**: the `c` token is the whole static key; the load adds the silent
  `loadUsesBoundedBlock` predicate
  (`getVMIContiguousLoadBlockCount` + `isKnownAddressAligned` + element width
  + the `load-safety` policy) and the silent
  `verifyFullOrSafeReadVRegChunksSilent` plan gate; the store reuses the shared
  `buildStorePhysicalPlan` gate.  The mask granularity and the aligned/unaligned
  choice stay procedure inputs read from the bound type, exactly like the
  deleted branches.
- **Procedure**: `lowerContiguousLoadParts` (VMIToVPTOPatternInternals1.cpp)
  and `lowerDenseContiguousStoreParts` (VMIToVPTOPatternInternals2.cpp) are the
  byte-for-byte extractions of the deleted contiguous branches, now shared by
  the rule pattern and the residual.  The drive patterns are thin adapters over
  them, respecting the design 8.3 declaration/procedure boundary.

## 5. The silent bounded-block and read-safety gates

The residual `OneToNVMILoadOpPattern` runs `lowerBoundedBlock` before its
physical plan and form dispatch, then `buildPhysicalPlan`
(`verifyFullOrSafeReadVRegChunks` then the footprint comparison), then the
deinterleaved branch, then the contiguous branch.  The rule pattern must
reproduce that ordering without becoming a second diagnostic source:

- The **bounded-block half** is the new silent `loadUsesBoundedBlock`: the same
  `denseOverReadAccepted` and `boundedRead` predicates as the deleted branch,
  with no emission and no `notifyMatchFailure`.  When it returns true the rule
  declines immediately, so the residual keeps owning the bounded block / scalar
  BRC form (sub-batch 2f) and the `load-safety=error` rejection.
- The **footprint half** (`getConvertedVRegTypesWithLayout` +
  `hasNoWiderFootprintThanContiguous`) is silent and is evaluated before the
  read-safety half, so a failed/false comparison declines before any over-read
  diagnostic can be emitted and a later residual retry reproduces the original
  ordering.
- The **read-safety half** reuses `verifyFullOrSafeReadVRegChunksSilent`; an
  `Error` rejection declines without a rewriter notification, while a
  `Warn`/`Policy` acceptance still emits the exact over-read warning/remark
  once.  The load pattern pre-checks the bounded-block gate before the safety
  gate so a decline there cannot have emitted a warning first.
- The **store** rule reuses the shared silent `buildStorePhysicalPlan`; a
  non-`None` failure tag declines and the residual keeps its exact per-axis
  diagnostic.

## 6. Deleted hand-written branches

| deleted symbol | anchor @183b76139 | replaced by |
|---|---|---|
| `OneToNVMILoadOpPattern::materializeAlignedContiguousParts` | P1:399-417 | `materializeAlignedContiguousLoadParts` |
| `OneToNVMILoadOpPattern::materializeUnalignedContiguousParts` | P1:425-459 | `materializeUnalignedContiguousLoadParts` |
| `OneToNVMILoadOpPattern::emitUnalignedLoadPart` | P1:461-474 | free `emitUnalignedLoadPart` |
| `OneToNVMILoadOpPattern::materializeContiguousLoadParts` | P1:476-494 | free `materializeContiguousLoadParts` |
| `OneToNVMILoadOpPattern::lowerContiguous` | P1:496-518 | `OneToNVMIRuleLoadContiguousOpPattern` -> `R_LOAD_C` |
| `OneToNVMIStoreOpPattern::emitAlignedContiguousStoreParts` | P2:631-667 | free `emitAlignedContiguousStoreParts` |
| `OneToNVMIStoreOpPattern::collectUnalignedStoreValues` | P2:669-698 | free `collectUnalignedStoreValues` |
| `OneToNVMIStoreOpPattern::materializeUnalignedStoreBase` | P2:700-713 | free `materializeUnalignedStoreBase` |
| `OneToNVMIStoreOpPattern::lowerContiguousStoreParts` | P2:715-750 | `OneToNVMIRuleStoreContiguousOpPattern` -> `R_STORE_C` |

The residual `OneToNVMILoadOpPattern` keeps L2 (bounded block / scalar BRC) and
the lane-stride / deinterleaved address-illegal fall-throughs; the residual
`OneToNVMIStoreOpPattern` keeps the S2-ineligible `deinterleaved = 4` layout
and the lane-stride fall-throughs.  Both remain the diagnostic source for
rejected shapes; the rule patterns decline without a diagnostic and carry
`PatternBenefit(2)`.

## 7. Verification

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new` RUN argv (609 files / 780 runs), oracle vs new, same temp root | **778/780 identical** (rc+stdout+stderr); the 2 deltas are the pre-existing run-to-run nondeterministic diagnostic *counts* of `vmi_reduction_element_types.pto` (vcadd/vcmax) and `vmi_vcvt_fptosi_new_paths_invalid.pto` (vcvt), proved by 20 repeated runs of the **same** build yielding 1..2 errors for each, load/store-unrelated |
| synthetic probes | 17 probes x 3 option sets (default, `load-safety=error`, `load-safety=warn`) | **51/51 byte-identical** |
| synthetic hits | aligned/un-aligned load/store, all element widths, bf16x2 store | `rule=R_LOAD_C`/`R_STORE_C status=hit` |
| per-rule coverage | rule trace over the frozen bind corpus | `R_LOAD_C` **45/45** frozen contiguous-unit loads, `R_STORE_C` **10/10** frozen contiguous-unit stores; the two `d4` probes correctly emit neither key |
| generated tables | `--check-cpp-rule-table` | **in sync** (cast + memory) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| shadow S1 | `--shadow-run` | bound 288/288, emittable 288/288, cases 95/95, L1/L2/L3 1.0 |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103 |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | entries=38, **380/380** identical, deterministic |
| handwritten emit | `--check-no-handwritten-emit --phase P4` | scopeOps=10, **H_op=0** |
| lit/vmi_new | `llvm-lit -s -j 64 test/lit/vmi_new` | **617 / 565 / 52**; 52-name fail set **name-identical** to the 2c+2d build |
| lit/vpto | `llvm-lit -s -j 32 test/lit/vpto` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=7, **errors=0, warnings=0** |

## 8. H_op / H_sym

| phase | scope ops | H_op | H_sym | residual |
|---|---:|---:|---|---|
| P1 | 9 | 0 | unknown (no registry dump) | none |
| P4 | 10 | 0 | unknown | none |

The **manifest is deliberately not updated**: `pto.vmi.load` and
`pto.vmi.store` are still only *partially* migrated, because the residual
`OneToNVMILoadOpPattern` keeps the bounded block / scalar BRC form (planed for
sub-batch 2f) and both residual patterns keep their address-illegal
fall-throughs; the store residual additionally keeps the S2-ineligible
`deinterleaved = 4` layout.  Adding the entries now would raise `H_op` from 0
to 2 without deleting the symbols, exactly the 2a/2b/2c+2d partial-migration
state.

## 9. Follow-up batching

| sub-batch | form | frozen occ | axes still to model |
|---|---|---:|---|
| 2f | bounded block / scalar BRC (L2) | ~5 dense load occurrences | block count, load-safety, single-lane arity; deletes the bounded-block half of `loadUsesBoundedBlock` |
| 3 | masked_load / gather / expand_load | 0 / 0 / 0 | static/all-active mask facts |

Migrating L2 (2f) and the store's `deinterleaved = 4` layout is the remaining
prerequisite for the `pto.vmi.load` / `pto.vmi.store` manifest entries.  A
memory legality manifest over the `VMILayoutSupport` memory queries and a
Python-side memory shadow scope remain open.

## 10. Open items

- The Python memory shadow scope (interp/`shadow.py`) is still cast-only, so
  this migration is evidenced by whole-module A/B plus synthetic probes, exactly
  as sub-batches 1, 2a, 2b and 2c+2d.
- The `ptoas` CLI runs the compiler through the Python-embedded
  `libPTOASCompiler.so`; that artifact must be rebuilt alongside
  `pto-test-opt` for the `ptoas` RUN argv to exercise the migration.
- The pinned `docs/designs/rulebase-td-skeleton/VMICommon.td` /
  `VMICastConvertRules.td` skeleton is still not updated by the executable-rule
  additions; the source of truth remains `s1_rulebase.MEMORY_RULES`
  (sub-batch 1 open item 5).
