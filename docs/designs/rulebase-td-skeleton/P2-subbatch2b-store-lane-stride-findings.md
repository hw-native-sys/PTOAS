<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P2 sub-batch 2b: pto.vmi.store dense lane-stride findings

> Status: **landed and measured**.  The dense `pto.vmi.store` contiguous
> lane-stride form (S1, the direct `pto.vsts dist = "PK_B16/32/64" | "PK4_B32"`
> emission) is the second dense memory form migrated to the rulebase: the memory
> rule rows `R_STORE_LS2`/`R_STORE_LS4`, the shared
> `lowerLaneStrideStoreParts` procedure, the split store physical plan and the
> C++ drive pattern are landed, the hand-written lane-stride branch is deleted,
> and every replayed RUN argv is byte-identical to the pre-deletion build,
> rejection paths included.  The template is
> [P2-subbatch2a-load-lane-stride-findings.md](P2-subbatch2a-load-lane-stride-findings.md);
> the P2 scope plan is
> [P2-memory-inventory-and-charter.md](P2-memory-inventory-and-charter.md).

## 1. Authoritative tree and change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `c6faa850e` (the 2a commit).
- Pre-deletion oracle: the `c6faa850e` build of `pto-test-opt` (md5
  `42112883736249e88acf2d39ee6c6895`) and of the Python-embedded compiler
  `libPTOASCompiler.so` (md5 `25d181ff8b1b13179a43bbd24c7048e6`), both
  captured before the edits.
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- `R_STORE_LS2`/`R_STORE_LS4`
    `MemRule` rows, `fact_store_lane_stride_dist`, `CPP_MEMORY_OP_CLASS["store"]`.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- `VMIRuleOpClass::Store`,
    the `lowerLaneStrideStoreParts` forward declaration and the
    `OneToNVMIRuleStoreLaneStrideOpPattern` drive pattern.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOMemoryInternals.cpp` -- the split
    `StorePhysicalPlan` / `buildStorePhysicalPlan` (silent, failure-tagged).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals2.cpp` -- the shared
    `createLaneStrideStoreMask` / `emitLaneStrideStorePart` /
    `emitLaneStrideStore` / `lowerLaneStrideStoreParts` procedures; the
    hand-written lane-stride branch and the residual `getContiguousStoreTypes`
    are deleted.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the rule
    pattern registration.

## 2. Store S1 form inventory and axes (measured at c6faa850e)

**Trigger axes** of the deleted `tryLowerLaneStrideStore`
(`P2:462-491@c6faa850e`), in evaluation order:

| # | axis | source | effect |
|---|---|---|---|
| A1 | value layout `contiguous` with `lane_stride in {2,4}` | `getDenseLaneStrideStoreDistToken` (MaskInt:1355) | the Layer-2 key `ls2`/`ls4` |
| A2 | element storage width | same function | selects the dist token: `ls2`+8/16/32 -> `PK_B16`/`PK_B32`/`PK_B64`; `ls4`+8 -> `PK4_B32`; anything else -> no S1 |
| A3 | mask granularity | `getDenseLaneStrideStoreMaskGranularity` (MaskInt:1363) | `ls2`+8 -> `b16`; `ls2`+16/32 -> `b32`; `ls4`+8 -> `b32` |
| A4 | physical part/chunk count | bound `VMIVRegType` | `emitLaneStrideStore` iterates every converted value part and skips zero-active-lane parts |
| A5 | direct-address legality | `isDirectMemoryDistAddressLegal(dest, off, elem, firstPart, Store, dist)` (Support.cpp:2476) | when it fails the deleted branch returned `false` and fell through to the residual |
| A6 | physical plan | residual `buildPhysicalPlan` (`P2:389-421`) | runs **before** the lane-stride branch; a plan failure pre-empted S1 |

**Mask-granularity axis is not a variant key.**  A3 is a total function of the
same (lane stride, element width) pair that fixes A2: for every dist token A2
can return, A3 returns a granularity (`b16`/`b32`).  The residual's
`"unsupported lane_stride store mask granularity"` failure therefore is
unreachable for a dist-legal value, and the granularity stays a procedure input
read from the bound type, not a rule variant.  S1 needs **no** 2b1/2b2 split.

**Frozen corpus** (the 147-case golden bind IR, parsed value layouts): 38 S1
store occurrences:

| dist token | ls / width | frozen occ |
|---|---|---:|
| `PK_B16` | ls2 / 8-bit (`i8`, `ui8`, packed f4x2) | 6 |
| `PK_B32` | ls2 / 16-bit (`f16`, `bf16`, `ui16`) | 10 |
| `PK_B64` | ls2 / 32-bit (`f32`) | 2 |
| `PK4_B32` | ls4 / 8-bit (`f8E4M3FN`, `i8`, `ui8`, packed f4x2) | 20 |

Lit corpus = `test/lit/vmi_new`; 14 files carry a lane-stride store, and the
per-token synthetic probes below pin each dist.

## 3. Sub-batch 2b selection

The form is symmetric with 2a (single static key on the bound layout token; the
element width only selects the dist/mask tokens; the only dynamic predicate is
address legality), with one extra obligation: the residual builds the physical
plan before its form dispatch, so the rule pattern must reproduce that gate.
That is the only axis 2b adds over 2a, and it is handled by section 5's split.
One sub-batch, no further split.

## 4. Rule, plan and fact

```text
{"R_STORE_LS2", VMIRuleOpClass::Store, "ls2", "StoreLaneStride"},
{"R_STORE_LS4", VMIRuleOpClass::Store, "ls4", "StoreLaneStride"},
```

- **Plan**: one `call:StoreLaneStride` step.  No new step vocabulary; the
  `call` kind plus `part=<procedure>` was introduced by sub-batch 1.  The
  shadow trace prints `[VMI-RE] ... rule=R_STORE_LS2 ... op=call
  part=StoreLaneStride`.
- **Fact**: `fact_store_lane_stride_dist` mirrors
  `getDenseLaneStrideStoreDistToken` (MaskInt:1355); the C++ guard is that token
  plus `isDirectMemoryDistAddressLegal(Store, token)` plus the physical-plan
  gate.
- **Procedure**: `lowerLaneStrideStoreParts` (VMIToVPTOPatternInternals2.cpp),
  the byte-for-byte extraction of the deleted `tryLowerLaneStrideStore`, now
  shared with the residual's `lowerByPhysicalPlan`.  The drive pattern is a
  thin adapter over it, respecting the design 8.3 declaration/procedure
  boundary.

## 5. The store physical-plan split

The deleted residual ran `buildPhysicalPlan` in `getLoweringInput` **before**
`lowerByPhysicalPlan` reached the lane-stride branch, so an S1-shaped store
whose physical plan could not be built was rejected by the hand-written path,
never emitted by it.  A higher-benefit rule pattern that skipped the plan would
change that reachable behavior.

`StorePhysicalPlan`, `StorePhysicalPlanFailure` and the silent
`buildStorePhysicalPlan(op, valueParts, valueVMIType, typeConverter)` now live
in `VMIToVPTOMemoryInternals.cpp` (before the emitter unit).  The residual's
`buildPhysicalPlan` is a thin wrapper that maps each failure tag back to the
exact original diagnostic (`"store requires known physical lanes per part"`,
`"failed to compute contiguous store footprint"`,
`"failed to compare store physical footprint"`); the rule pattern calls the
same function and declines silently on any non-`None` tag, leaving the
residual the sole diagnostic source.  The two callers apply the identical
predicate, so the gate cannot drift.

## 6. Deleted hand-written branch

| deleted symbol | anchor @c6faa850e | replaced by |
|---|---|---|
| `OneToNVMIStoreOpPattern::buildPhysicalPlan` body | P2:389-421 | `buildStorePhysicalPlan` + diagnostic wrapper |
| `OneToNVMIStoreOpPattern::getContiguousStoreTypes` | P2:447-460 | `getConvertedVRegTypesWithLayout` inside `buildStorePhysicalPlan` |
| `OneToNVMIStoreOpPattern::tryLowerLaneStrideStore` | P2:462-491 | `OneToNVMIRuleStoreLaneStrideOpPattern` -> `R_STORE_LS2/LS4` |
| `createLaneStrideStoreMask` | P2:656-691 | shared free procedure |
| `emitLaneStrideStorePart` | P2:693-713 | shared free procedure |
| `emitLaneStrideStore` | P2:715-738 | shared free procedure |

The residual `OneToNVMIStoreOpPattern` keeps every other form (S2
deinterleaved d2, S3 contiguous aligned/unaligned) and is deliberately silent
about the lane-stride key, so it remains the diagnostic source for rejected
shapes; the rule pattern declines without a diagnostic and carries
`PatternBenefit(2)`.

## 7. Verification

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new` RUN argv (617 cases / 793 runs), oracle vs new | **792/793 identical** (rc+stdout+stderr) after normalising the two tool paths and the per-run temp dirs; the single delta is the pre-existing, run-to-run nondeterministic count of the repeated `pto.vmi.negi` diagnostics in `vmi_ptoas_cli_integer_vneg_layout.pto` (proved 1..6 with **both** builds, store-unrelated) |
| synthetic probes | `p_pk_b16` ls2 u8, `p_pk_b32` ls2 f16, `p_pk_b64` ls2 f32, `p_pk4_b32` ls4 u8 | **byte-identical**, exit 0, each emits its token (`PK_B16`/`PK_B32`/`PK_B64`/`PK4_B32`) |
| synthetic rejection | `p_rej_addr` (unknown-alignment offset -> residual), `p_rej_contig` (non-key contiguous), `p_rej_dist` (ls4 f16, unsupported -> residual reject) | **byte-identical** including exit 1 / stderr |
| golden bind probes | the four frozen bind modules carrying `PK_B16`/`PK_B32`/`PK_B64`/`PK4_B32` | **byte-identical** |
| per-rule marker | `-vmi-to-vpto=vmi-rule-emit=shadow` | `rule=R_STORE_LS2/LS4 status=hit` on the four probes; 0 hits on `p_rej_addr` |
| generated tables | `--check-cpp-rule-table` | **in sync** (cast + memory) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| shadow S1 | `--shadow-run` | bound 288/288, emittable 288/288, cases 95/95, L1/L2/L3 1.0 |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103 |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | entries=38, **380/380** identical, deterministic |
| handwritten emit | `--check-no-handwritten-emit --phase P4` | scopeOps=10, **H_op=0** |
| lit/vmi_new | `llvm-lit -s -j 64 test/lit/vmi_new` | **617 / 565 / 52**; 52-name fail set **name-identical** |
| lit/vpto | `llvm-lit -s -j 32 test/lit/vpto` | **630 / 629 / 1**; fail set name-identical |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=6, **errors=0, warnings=0** |

## 8. H_op / H_sym

| phase | scope ops | H_op | H_sym | residual |
|---|---:|---:|---|---|
| P1 | 9 | 0 | unknown (no registry dump) | none |
| P4 | 10 | 0 | unknown | none |

The **manifest is deliberately not updated**: `pto.vmi.store` is only
*partially* migrated, so its forbidden symbol `OneToNVMIStoreOpPattern` must
stay registered for forms S2/S3.  Adding the manifest entry now would raise
`H_op` from 0 to 1 without deleting the symbol.  This mirrors the 2a state
(section 8 of the 2a findings).

## 9. Follow-up batching

| sub-batch | form | frozen occ | axes still to model |
|---|---|---:|---|
| 2c | load direct deinterleaved (L3) | 6 | footprint, arity, `DINTLV` dist, address |
| 2d | store deinterleaved d2 (S2) | 15 | footprint, full chunks, even arity, `INTLV` dist, address |
| 2e | dense contiguous aligned/unaligned (L4/S3) | 55 / 10 | `G04` load-safety variant key, `G06` alignment, `G07` block count, `G08` footprint, `G09` dist tokens |
| 2f | bounded block / scalar BRC (L2) | small | block count, load-safety, single-lane arity |
| 3 | masked_load / gather / expand_load | 0 / 0 / 0 | static/all-active mask facts |

Suggested order unchanged: **2c+2d** (deinterleaved pair, same dist contracts),
then **2e**, then **2f**.  A memory legality manifest over the
`VMILayoutSupport` memory queries and a Python-side memory shadow scope remain
open (sub-batch 1 section 6).

## 10. Open items

- The Python memory shadow scope (interp/`shadow.py`) is still cast-only, so
  this migration is evidenced by whole-module A/B plus synthetic probes, exactly
  as sub-batches 1 and 2a.
- The `ptoas` CLI runs the compiler through the Python-embedded
  `libPTOASCompiler.so`; that artifact must be rebuilt alongside
  `pto-test-opt` for the `ptoas` RUN argv to exercise the migration.
- The pinned `docs/designs/rulebase-td-skeleton/VMICommon.td` /
  `VMICastConvertRules.td` skeleton is still not updated by the
  executable-rule additions; the source of truth remains
  `s1_rulebase.MEMORY_RULES` (sub-batch 1 open item 5).
