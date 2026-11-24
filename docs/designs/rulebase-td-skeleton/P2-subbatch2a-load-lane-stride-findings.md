<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P2 sub-batch 2a: pto.vmi.load dense lane-stride findings

> Status: **landed and measured**.  The dense `pto.vmi.load` contiguous lane-stride
> form (`ls2`/`ls4`, the direct `pto.vlds dist = "UNPK_B8/16/32" | "UNPK4"`
> emission) is the first dense load/store form migrated to the rulebase: the
> memory rule rows `R_LOAD_LS2`/`R_LOAD_LS4`, the C++ drive pattern and the
> Python rule data are landed, the hand-written lane-stride branch is deleted,
> and every lowered module is byte-identical to the pre-deletion build,
> rejection paths included.  The P2 scope plan is
> [P2-memory-inventory-and-charter.md](P2-memory-inventory-and-charter.md); the
> sub-batch 1 precedent is
> [P2-subbatch1-group-slot-load-findings.md](P2-subbatch1-group-slot-load-findings.md).

## 1. Authoritative tree and change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `be17f8c69`.
- Pre-deletion oracle: the `be17f8c69` build of `pto-test-opt` (md5
  `88ea0db1c78284a776089b8a705e5ce2`), captured before the edits.
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- `R_LOAD_LS2`/`R_LOAD_LS4`
    `MemRule` rows, `fact_load_lane_stride_dist`, `CPP_MEMORY_OP_CLASS["load"]`.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- `VMIRuleOpClass::Load`,
    the `lowerLoadLaneStrideParts` forward declaration and the
    `OneToNVMIRuleLoadLaneStrideOpPattern` drive pattern.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals1.cpp` -- the shared
    `lowerLoadLaneStrideParts` procedure; the hand-written branch
    (`materializeLaneStrideParts`, `lowerLaneStride`, `getLoadLaneStrideDist`
    and the `matchAndRewrite` call site) is deleted.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the rule
    pattern registration.

## 2. Load / store form inventory (measured at be17f8c69)

Frozen corpus = the 149-case golden bind IR (`shadow/golden/*/bind.*`), the
set the shadow L3 diff replays.  Lit corpus = `test/lit/vmi_new` (617 cases);
the per-op lit occurrence counts are the charter section 1.2 numbers
(`load` 82 occ / 42 files, `store` 55 / 37).

**Frozen layout distribution** (parse of the bound `pto.vmi.load`/`store`
type; store counts its value operand):

| op | contiguous ls=1 | contiguous ls=2 | contiguous ls=4 | deinterleaved | total |
|---|---:|---:|---:|---:|---:|
| `pto.vmi.load` | 45 | 6 | 4 | 6 (d=2) | 61 |
| `pto.vmi.store` | 10 | 18 | 20 | 15 (d=2 14, d=4 1) | 63 |

**Load form axes** (`OneToNVMILoadOpPattern`, 503 lines, P1:80-581):

| # | form | trigger axes | emitted VPTO |
|---|---|---|---|
| L1 | lane-stride | layout `ls{2,4}`, element width 8/16/32, `isDirectMemoryDistAddressLegal(Load, UNPK_*)` | `vlds dist=UNPK_B{8,16,32}`/`UNPK4` per part |
| L2 | bounded block | `getVMIContiguousLoadBlockCount`, `VMILoadSafetyPolicy`, 32B alignment, element width >=16, single result part | `vsldb` (multi-block), `vlds BRC_B*` (single lane) |
| L3 | direct deinterleaved | layout `d{2,4}`, `noWiderThanFootprint`, arity % factor, address legal | `vldsx2 dist=DINTLV_B*` (+ `vdintlv` for d4) |
| L4 | contiguous | `verifyFullOrSafeReadVRegChunks` (load-safety + 32B alignment), `noWiderThanFootprint`, aligned vs unaligned address | `vlds` NORM, or `vldas`+`vldus` stateful stream |

**Store form axes** (`OneToNVMIOpPattern`, 457 lines, P2:369-824):

| # | form | trigger axes | emitted VPTO |
|---|---|---|---|
| S1 | lane-stride | layout `ls{2,4}`, element width, mask granularity, address legal | `vsts dist=PK_B{16,32,64}`/`PK4_B32` per part |
| S2 | deinterleaved d2 | `getStoreLayoutFact` d2, `fullPhysicalChunks`, `noWiderThanFootprint`, even arity, address legal | `vstsx2 dist=INTLV_B*` |
| S3 | contiguous | aligned vs unaligned address, `checkFullDataPhysicalChunks`, active lanes, mask granularity | `vsts` (+mask) or `vstas`/`vstus` stateful stream |

Shared axes: element width (8/16/32), physical part/chunk count,
`fullPhysicalChunks`, `hasNoWiderFootprintThanContiguous`, address legality;
load only: `VMILoadSafetyPolicy` pass option (`load-safety=error|policy`),
`getVMIContiguousLoadBlockCount`; store only: mask granularity.

**Emitted VPTO memory instruction frequency** in the frozen lower corpus (all
memory ops, so the `1PT_*`/`PK4_B32`/`INTLV` counts include
group/masked/interleave as well): `vlds` 83 (plain 35, `BRC_B*` 38,
`UNPK_*` 10), `vldas` 4, `vldus` 13, `vldsx2 DINTLV_*` 15, `vsldb` 8,
`vsts` 34 (+ `PK_B16` 7, `PK_B32` 35, `PK_B64` 2, `PK4_B32` 55,
`NORM_B8` 5, `NORM_B16` 1, `1PT_B8/16/32` 61), `vstus` 24, `vstas` 16,
`vstsx2 INTLV_B32` 17, `vsstb` 1.

## 3. Sub-batch 2a selection and reasons

**Selected: the dense `pto.vmi.load` contiguous lane-stride form (L1).**

1. **Single static key, first branch.** The whole form is keyed by the bound
   layout token alone (`ls2`/`ls4`); the element width only selects the dist
   token via `getDenseLaneStrideLoadDistToken`.  No
   `VMILoadSafetyPolicy`, block-count, footprint or chunk-fullness variant is
   read, so the memory schema needs no new variant/option key.
2. **No load-safety / bounded-block / aligned-vs-unaligned decision tree.**
   `lowerLaneStride` is resolved before `lowerBoundedBlock` and
   `buildPhysicalPlan`; the only dynamic predicate is the per-dist
   `isDirectMemoryDistAddressLegal`, which is purely address legality and can
   be a rule guard.  When it fails the deleted branch already fell through to
   the residual contiguous path, so keeping that fallback in the residual makes
   the excision behaviour-preserving.
3. **Smallest complete form.** ~40 emitter lines (vs ~100 for the
   deinterleaved load and the whole contiguous fallback at ~200).
4. **Frozen + lit coverage.** 10 frozen occurrences (6 `ls2`, 4 `ls4`) across
   the lane-stride / extui / fp8 corpus, plus 5 lit cases, so the A/B byte diff
   has real evidence without a re-freeze.

## 4. Rule, plan and fact

```text
{"R_LOAD_LS2", VMIRuleOpClass::Load, "ls2", "LoadLaneStride"},
{"R_LOAD_LS4", VMIRuleOpClass::Load, "ls4", "LoadLaneStride"},
```

- **Plan**: one `call:LoadLaneStride` step.  No new step vocabulary; the
  `call` kind plus `part=<procedure>` was introduced by sub-batch 1.  The
  shadow trace prints `[VMI-RE] ... rule=R_LOAD_LS2 ... op=call
  part=LoadLaneStride`.
- **Fact**: `fact_load_lane_stride_dist` mirrors
  `getDenseLaneStrideLoadDistToken` (MaskInt:1301-1320); the C++ guard is that
  token plus `isDirectMemoryDistAddressLegal(Load, token)`.
- **Procedure**: `lowerLoadLaneStrideParts`
  (VMIToVPTOPatternInternals1.cpp), the byte-for-byte extraction of the deleted
  `materializeLaneStrideParts`.  The drive pattern is a thin adapter over it,
  so the declaration/procedure boundary (design 8.3) is respected.

## 5. Deleted hand-written branch

| deleted symbol | anchor @be17f8c69 | replaced by |
|---|---|---|
| `OneToNVMILoadOpPattern::materializeLaneStrideParts` | P1:206-234 | `lowerLoadLaneStrideParts` |
| `OneToNVMILoadOpPattern::lowerLaneStride` | P1:236-248 | `OneToNVMIRuleLoadLaneStrideOpPattern` -> `R_LOAD_LS2/LS4` |
| `OneToNVMILoadOpPattern::getLoadLaneStrideDist` | P1:507-521 | `getDenseLaneStrideLoadDistToken` + `isDirectMemoryDistAddressLegal` in the drive pattern |
| the `matchAndRewrite` call site | P1:545-553 | the drive pattern's Layer 2 lookup |

The residual `OneToNVMILoadOpPattern` keeps every other form (L2-L4) and is
deliberately silent about the lane-stride key, so it remains the diagnostic
source for rejected shapes; the rule pattern declines without a diagnostic and
carries `PatternBenefit(2)`.

## 6. Verification

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new` RUN argv (680 runs / 617 cases), oracle vs new | **identical** (rc + stdout + stderr); the sole report delta is the argv[0] program name in one cl error, verified equal after normalisation |
| synthetic probes | `p_a` ls2 f16, `p_c` ls4 u8, `p_e` ls2 f32 (`UNPK_B32`) | **byte-identical**, exit 0, `rule=R_LOAD_LS2/LS4 status=hit` |
| synthetic rejection | `p_b` unaligned ls2 f16 (guard fails -> residual), `p_d` unsupported ls4 f16 | **identical incl. exit 1** and stderr |
| alignment rejection | `vmi_short_load_alignment_invalid.pto` (`load-safety=error`, `-verify-diagnostics`) | **identical stderr**, same expected-error lines |
| generated tables | `--check-cpp-rule-table` | in sync (cast + memory) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| shadow S1 | `--shadow-run` | bound 288/288, emittable 288/288, cases 95/95, L1/L2/L3 1.0 |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103 |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | entries=38, **380/380** identical, deterministic |
| handwritten emit | `--check-no-handwritten-emit --phase P4` | scopeOps=10, **H_op=0** |
| lit/vmi_new | `llvm-lit -s -j 64 test/lit/vmi_new` | **617 / 565 / 52**; 52-name fail set **name-identical** |
| lit/vpto | `llvm-lit -s -j 32 test/lit/vpto` | **630 / 629 / 1**; fail set name-identical |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0, warnings=0** |

## 7. H_op / H_sym

| phase | scope ops | H_op | H_sym | residual |
|---|---:|---:|---|---|
| P1 | 9 | 0 | unknown (no registry dump) | none |
| P4 | 10 | 0 | unknown | none |

The **manifest is deliberately not updated**: `pto.vmi.load` is only
*partially* migrated, so its forbidden symbol `OneToNVMILoadOpPattern` must
stay registered for forms L2-L4.  Adding the manifest entry now would raise
`H_op` from 0 to 1 without deleting the symbol.  This mirrors the P1
partial-migration state (A-14 section 3.4): the manifest entry lands only when
the whole op is migrated and the pattern is deleted.  Coverage and manifest thus
stay consistent.

## 8. Follow-up batching

| sub-batch | form | frozen occ | axes still to model |
|---|---|---:|---|
| 2b | store lane-stride (S1) | 38 | same as L1 + `checkFullDataPhysicalChunks` + mask granularity (the store runs `buildPhysicalPlan` first) |
| 2c | load direct deinterleaved (L3) | 6 | footprint, arity, `DINTLV` dist, address |
| 2d | store deinterleaved d2 (S2) | 15 | footprint, full chunks, even arity, `INTLV` dist, address |
| 2e | dense contiguous aligned/unaligned (L4/S3) | 55 / 10 | `G04` load-safety variant key, `G06` alignment, `G07` block count, `G08` footprint, `G09` dist tokens |
| 2f | bounded block / scalar BRC (L2) | small | block count, load-safety, single-lane arity |
| 3 | masked_load / gather / expand_load | 0 / 0 / 0 | static/all-active mask facts |

Suggested order: **2b** (symmetric with 2a and the largest frozen coverage;
needs the store `buildPhysicalPlan` split), then **2c+2d** (deinterleaved
pair, same dist contracts), then **2e** (requires the `G04` variant-key schema
extension and the `VMILoadSafetyPolicy` option key), then **2f**.  A memory
legality manifest over the `VMILayoutSupport` memory queries and a Python-side
memory shadow scope remain open (sub-batch 1 section 6).

## 9. Open items

- The Python memory shadow scope (interp/`shadow.py`) is still cast-only, so
  this migration is evidenced by whole-module A/B plus synthetic probes, exactly
  as sub-batch 1.
- The pinned `docs/designs/rulebase-td-skeleton/VMICommon.td`/`VMICastConvertRules.td`
  skeleton is still not updated by the executable-rule additions; the source of
  truth remains `s1_rulebase.MEMORY_RULES` (sub-batch 1 open item 5).
