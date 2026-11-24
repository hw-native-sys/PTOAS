<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P2 (memory ops) — inventory, sub-batch 1 charter and A0-equivalent design delta

> Status: **charter landed; sub-batch 1 subsequently implemented and measured.** This is the P2
> counterpart of the P1 A0 sprint ([vmi-lowering-rulebase-A0-emission-facts.md](vmi-lowering-rulebase-A0-emission-facts.md), commit
> 4bea912e6): it inventories the memory class, selects sub-batch 1, fixes the primitives / facts /
> schema / procedure-library boundary / shadow-and-deletion criteria, and records the measured
> baseline. The sub-batch 1 implementation is recorded separately in
> [P2-subbatch1-group-slot-load-findings.md](P2-subbatch1-group-slot-load-findings.md).
>
> Authoritative tree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
> `feature/vmi-layout-solver-cost-rework`, base `d4b59bbe46`. All `alias:line` anchors are
> relative to that commit. The P1 cast/token conversion is complete there (A-7..A-17): nine cast
> classes migrated, `H_op=0`/`H_sym=0`, and the three shadow gates green (section 5).

Aliases reused from A0 (same paths): `P0` = VMIToVPTOPatternInternals0.cpp, `P1` = …1.cpp,
`P2` = …2.cpp, `P3` = …3.cpp, `P4` = …4.cpp, `P7` = …7.cpp, `LowerUnified` =
lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp, `VMICommon.td` =
docs/designs/rulebase-td-skeleton/VMICommon.td, `S1` = tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py,
`interp` = tools/vmi-rulegen/vmi_rulegen/interp.py, `shadow` = tools/vmi-rulegen/vmi_rulegen/shadow.py,
`Emitter` = lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp, `Table.gen` =
lib/PTO/Transforms/VMIToVPTO/VMIRuleTable.gen.inc, `VMIOps.td` = include/PTO/IR/VMIOps.td,
`Support.h` = include/PTO/Transforms/VMILayoutSupport.h, `Support.cpp` =
lib/PTO/Transforms/VMI/VMILayoutSupport.cpp.

---

## 0. Summary (one page)

The memory class is the design doc's **P4** phase (§7.1 row `P4 访存 load/store/masked/deinterleave/group_*`).
It is two layers, exactly like the cast class:

- **Layer 1** — `pto.vmi.vload` / `pto.vmi.vstore` (unified) split into the legacy memory ops in
  `LowerUnified:399-637` (`lowerVLoad`/`lowerVStore`). These are the two most frequent ops in the
  617-case lit corpus (561 `vstore` occurrences / 163 files, 478 `vload` / 127 files).
- **Layer 2** — the legacy memory ops lower to VPTO in `P1`/`P2`/`P3`/`P4`; these are the
  per-op hand-written emitters the manifest must delete.

**Sub-batch 1 = `pto.vmi.group_slot_load`** (single legacy op). It is the smallest complete slice
by measured size: a **53-line** conversion pattern (`P2:13-64`) whose whole body delegates to the
op-independent procedure `lowerGroupSlotLoadParts` (`P1:1332-1354`, itself a 3-way split over
`slots∈{8,1}`), with a single layout-family key (`group_slots`, pattern rejects every other layout at
`P2:23-28`), **11** occurrences already inside the frozen golden bind IR, **28** occurrences in the
617-case lit corpus, and **no** pass-option axis. It is the only memory op that can be keyed with
**one** Layer-2 rule and **one** procedure-call step, so it validates the memory schema extension at
minimum risk.

Dense `load`/`store` carry the most volume (61/63 frozen, 82/55 lit) but are **deliberately not**
sub-batch 1: their emitters are 503/457 lines and read three axes that the cast schema does not yet
model (alignment, block count, the load-safety pass option `F26`). They are sub-batch 2.

This document fixes the design; it does not implement the drive path or delete any pattern. Section 6
lists the exact next increments.

---

## 1. Memory-class inventory (measured)

### 1.1 Scope and layer split

| source op | Layer 1 split (`LowerUnified`) | legacy Layer-2 op(s) |
|---|---|---|
| `pto.vmi.vload` | `lowerVLoad:494-508` | `VMILoadOp` (continuous), `VMIDeinterleaveLoadOp` (dintlv), `VMIGroupBroadcastLoadOp` (brc), `VMIGroupSlotLoadOp` (group, count==numGroups), `VMIGroupLoadOp` (group), `VMIStrideLoadOp` (block_stride) |
| `pto.vmi.vstore` | `lowerVStore:614-637` | `VMIGroupStoreOp` (group / dense-aliased), `VMIStrideStoreOp` (block_stride), `VMIStoreOp` / `VMIMaskedStoreOp` (continuous), `VMIInterleaveStoreOp` (intlv) |
| (direct legacy ops) | — | `VMIMaskedLoadOp`, `VMIGatherOp`, `VMIExpandLoadOp`, `VMIScatterOp`, `VMICompressStoreOp`, `VMIShuffleOp` |

The Layer-1 split is the `pto.vmi.vcvt` analogue: P1 left `lowerVCvt` frozen and out of scope
(A-14 §1.1). The P2 charter therefore scopes **Layer 2 only** for sub-batch 1 and keeps
`lowerVLoad`/`lowerVStore` byte-identical.

### 1.2 Corpus distribution

Lit corpus = `test/lit/vmi_new` (617 `.pto`). Frozen corpus = the S0 golden bind IR
(`shadow/golden/*/bind.*.generic.mlir`, 149 cases) — this is the set the shadow L3 diff replays.
Counts are occurrences (not files), measured at `d4b59bbe46`.

| legacy op | lit occ | lit files | frozen bind occ | Layer-2 pattern lines | owner | forbidden symbol |
|---|---:|---:|---:|---:|---|---|
| `load` | 82 | 42 | 61 | 503 | `P1:80-582` | `OneToNVMILoadOpPattern` |
| `store` | 55 | 37 | 63 | 457 | `P2:422-878` | `OneToNVMIStoreOpPattern` |
| `group_store` | 68 | 41 | 31 | 1176 | `P3:19-1194` | `OneToNVMIGroupStoreOpPattern` |
| `masked_store` | 26 | 20 | 20 | 237 | `P3:1195-1431` | `OneToNVMIMaskedStoreOpPattern` |
| `group_slot_load` | 28 | 11 | 11 | **53** | `P2:13-65` | `OneToNVMIGroupSlotLoadOpPattern` |
| `group_load` | 22 | 15 | 1 | 337 | `P1:794-1130` | `OneToNVMIGroupLoadOpPattern` |
| `group_broadcast_load` | 6 | 3 | 4 | 624 | `P3:1432-2055` | `OneToNVMIGroupBroadcastLoadOpPattern` |
| `deinterleave_load` | 3 | 2 | 2 | 211 | `P1:583-793` | `OneToNVMIDeinterleaveLoadOpPattern` |
| `masked_load` | 4 | 2 | 0 | 91 | `P2:66-156` | `OneToNVMIMaskedLoadOpPattern` |
| `gather` | 5 | 4 | 0 | 90 | `P2:157-246` | `OneToNVMIGatherOpPattern` |
| `expand_load` | 12 | 7 | 0 | 175 | `P2:247-421` | `OneToNVMIExpandLoadOpPattern` |
| `interleave_store` | 1 | 1 | 0 | 194 | `P2:879-1072` | `OneToNVMIInterleaveStoreOpPattern` |
| `stride_load` | 5 | 4 | 0 | 82 | `P4:46-127` | `OneToNVMIStrideLoadOpPattern` |
| `stride_store` | 2 | 2 | 0 | 101 | `P4:128-228` | `OneToNVMIStrideStoreOpPattern` |
| `scatter` | 13 | 4 | 0 | 57 | `P4:229-285` | `OneToNVMIScatterOpPattern` |
| `compress_store` | 7 | 4 | 0 | 63 | `P4:1672-1734` | `OneToNVMICompressStoreOpPattern` |
| `broadcast` (scalar→vreg, not a memory access) | 17 | 12 | 19 | 511 | `P0:619-1130` | `OneToNVMIBroadcastOpPattern` |

Registration block: `P7:593-618` (`populateVMIStructuralAndMemoryPatterns`). The three
load-safety-carrying patterns are registered separately at `P7:612-618`.

### 1.3 Implementation distribution (what is re-usable)

The migration difficulty is not the pattern line count; it is how much of the decision logic is
**op-independent** (already a shared procedure) versus inline per-op branching.

- **`group_slot_load`** — the whole `matchAndRewrite` (`P2:18-63`) only validates the layout
  (`isGroupSlots() && slots>0`, `P2:23-28`), converts operands and result types, then calls
  `lowerGroupSlotLoadParts(op, source, offset, sourceGroupStride, resultVMIType, resultTypes,
  numGroups, rewriter, results)` (`P2:56-60`). That procedure takes `Operation*` and plain
  values (`P1:1332-1335`), so it is already op-independent. The only branch keys are `slots` (8 vs 1,
  `P1:1343-1352`) and `numGroups`, both read from the bound result layout/attr.
- **masked_load / gather / expand_load** share `lowerPointwisePhysicalParts` and the
  `materialize*Part` helpers; they also read `verifyFullOrSafeReadVRegChunks` (`P2:137`) and so
  pull in the load-safety axis.
- **masked_store / scatter** share `createMaskedStorePredicate` (`P3:1288`, `P4:217,270`);
  scatter additionally has `lowerByteScatter` (`P4:186`).
- **load / store / group_load / group_store / group_broadcast_load** own large inline decision trees
  (alignment, block count, footprint, dist token selection) — sub-batches 2-4.

### 1.4 Layer-2 legality oracle (analogue of `getCastLayoutFacts`)

The cast class pinned `getCastLayoutFacts` / `getSameWidthCastLayoutFact` /
`getBitcastLayoutFactsForLayout` (design §7.2). The memory class already has the same shape of
per-op query API in `Support.h` / `Support.cpp`:

| op | query | anchor |
|---|---|---|
| `group_slot_load` | `getGroupSlotLoadLayoutFact(resultType, numGroups, ...)` | `Support.h:498-501`, `Support.cpp:2037-2057` |
| `store` | `getStoreLayoutFact` / `getPreferredStoreLayoutFact` | `Support.h:357-364` |
| `masked_store` | `getMaskedStoreLayoutFact` / preferred | `Support.h:365-372` |
| `load` | `getLoadLayoutFact` | `Support.h:339-341`, `Support.cpp:1567-1597` |
| `masked_load` | `getMaskedLoadLayoutFact` | `Support.h:374-376` |
| `deinterleave_load` | `getPreferredDeinterleaveLoadLayoutFact` / `…FactsForLayout` | `Support.h:343-355` |
| `group_load` | `getGroupLoadLayoutFact` | `Support.h:506-513` |
| `group_store` | `getGroupStoreLayoutFact` / `…ForLayout` | `Support.h:515-533` |
| `group_broadcast_load` | `getGroupBroadcastLoadLayoutFact` / `…DirectFact` | `Support.h:586-595` |
| `interleave_store` | `getInterleaveStoreSupport` | `Support.h:502-505` |

These queries are the P2 legality oracle the frozen manifest must be derived from, exactly as
`--freeze-hand-rows --oracle` derives the cast rows.

---

## 2. Sub-batch 1 selection and reasons

**Selected: `pto.vmi.group_slot_load`** (one legacy op, one key family, one procedure).

Measured reasons, in order:

1. **Smallest decision surface.** 53 pattern lines, all of them validation + delegation; the branch
   keys (`slots`, `numGroups`) are parameters of the shared procedure. No candidate has both this
   small an emitter and non-zero frozen coverage.
2. **Single Layer-2 key.** The pattern accepts exactly `layout.isGroupSlots() && layout.getSlots()>0`
   (`P2:23-28`) and `getGroupSlotLoadSlots` rejects any `slots ∉ {1,8}` (`P1:1324-1326`). Element
   width is carried by the result type, `num_groups` by the attr. So the key
   `(op=group_slot_load, dstLayout=gs*, slots∈{1,8})` with guard `getGroupSlotLoadLayoutFact` covers
   the op with **no variants**.
3. **Existing coverage in the frozen corpus.** 11 `group_slot_load` occurrences span the cast-scoped
   golden (`vmi_to_vpto_group_slot_load`, `vmi_to_vpto_gs1_consumer_matrix`,
   `vmi_to_vpto_extui_compact_vl4`, `vmi_to_vpto_group_slot_truncf_slots8`), so the L3 whole-module
   byte diff has real evidence without a re-freeze; 28 lit occurrences / 11 files give the negative
   and shape sweep.
4. **No new pass-option axis.** It does not read the load-safety policy (`F26`) or alignment; those
   are confined to `load`/`masked_load`/`expand_load` (sub-batch 2), so sub-batch 1 cannot perturb
   the fastmath/load-safety axes the cast work froze.
5. **Procedure-driven step.** The rule declares one `call:GroupSlotLoad` step; the procedure emits its
   `pset_b*`/`addptr`/`vsldb`/`vzunpack`/`vcvt`/`vselr`/`vadds`/`vci`/`vshrs`/`vlds`/`vsts`/
   `vstus`/`vstas` sequence internally. This is the first exercise of the "procedure call step"
   vocabulary extension (section 3.3) and it is the only memory op that needs no other extension.

Measured IR anchor (frozen, `vmi_to_vpto_group_slot_load`): the `slots=8 -> f32` case lowers to
`pset_b32 PAT_VL8` + `addptr` + `vsldb` (`lower.CHECK.line9.generic.mlir:4-8`), and the `slots=1`
case to eight `vlds dist=BRC_B32` + `addi` (`…:19-33`).

**Explicitly deferred (and why):**

- **Sub-batch 2 — `load` + `store`** (61/63 frozen, 82/55 lit). Highest volume, but 503/457-line
  emitters, and they read `getVMIContiguousLoadBlockCount`, `isKnownAddressAligned` /
  `kMemoryAccessAlignmentBytes`, `hasNoWiderFootprintThanContiguous`, `VMILoadSafetyPolicy`
  (`P1:88-135,172-204`; `P2:630-697`). These are new facts that must be modelled and, for the load
  safety policy, a new variant/option key.
- **Sub-batch 3 — `masked_store`, `masked_load`, `gather`, `expand_load`** (20 frozen
  masked_store): shared predicate/pointwise procedures, but they add mask-arity and static/runtime
  mask facts.
- **Sub-batch 4 — `group_load`, `group_store`, `group_broadcast_load`** (31 frozen group_store):
  largest emitters, group/stride shape axes.
- **Sub-batch 5 — `stride_load`, `stride_store`, `scatter`, `interleave_store`, `compress_store`,
  `deinterleave_load`**: low/zero frozen coverage; only after the frozen corpus is re-frozen wide
  enough to give them a byte-level golden.

---

## 3. P2 A0-equivalent design delta

### 3.1 Primitives and step vocabulary (what must be extended)

The cast class declared 11 T1 primitives (E00-E10) and 21 T2 procedures (E11-E32). The memory class
adds **no new T1 op sequence** for sub-batch 1 (procedure-driven rules declare a single
`CallProcedure` step), but the T2 inventory must be extended because the memory procedures emit
ops the cast slice never declared:

| id | op | anchor | note |
|---|---|---|---|
| E33 | `pto.vsldb` | `P1:1208` (`group_slot_load slots8`), `P1:75` (bounded block load), `P1:897` (group load), `lower.CHECK:7` | block-stride load |
| E34 | `pto.vldsx2` / `pto.vstsx2` | `P1:272-277,303-313` | already E29/E30, confirmed |
| E35 | `pto.vgather2` / `pto.vgather2bc` | `P2:175-181` | gather, 16-bit vs other |
| E36 | `pto.vscatter` | `P4:276` | scatter |
| E37 | `pto.vsqz` | `P4:1637,1696` | compress / compress_store |
| E38 | `pto.init_align` / `pto.vstur(POST_UPDATE)` / `pto.vstar` | `P4:1697-1702` | compress_store |
| E39 | `pto.vstus` / `pto.vstas` | `lower.CHECK:46-47` (via the paired `group_store`), `P3:57`-or-later | unaligned/aligned store, already E31; belongs to the store sub-batches, not sub-batch 1 |
| E40 | `pto.vldas` | `P1:392` | aligned load, already E32 |

**Vocabulary extension for sub-batch 1**: exactly one new `VMIEmitStep` kind —
`op = "call"` with a `procedure` id (`"GroupSlotLoad"`). Nothing else. The `vmi_procedures.py`
renderer gains the `call` token. This is the minimal possible extension and keeps the cast
`op` step stream untouched.

### 3.2 Facts

The cast slice's 28 facts are f00-f27 (A0 §b). The memory class needs these groups; the sub-batch 1
subset is marked.

| id | fact | predicate / source |归属 | sub-batch 1? |
|---|---|---|---|---|
| G00 | group-slot load legality | `getGroupSlotLoadLayoutFact` (`Support.cpp:2037-2057`) | **guard** | **yes** |
| G01 | group-slot count | `layout.getSlots()` (`Support.cpp:2057`); `getGroupSlotLoadSlots` (`P1:1300-1331`) | procedure input | **yes** |
| G02 | num groups | `op.getNumGroupsAttr()` (`P2:53`) | **Layer 2 key** | **yes** |
| G03 | source-group stride | adaptor operand (`P2:36-39`) | procedure input | **yes** |
| G04 | load-safety policy | `VMILoadSafetyPolicy` (`P1:82`; `P9:14-25`) | variant key | no (sub-batch 2) |
| G05 | stable-gather masked load | `enableStableGatherMaskedLoad` (Passes.td) | variant/guard | no (sub-batch 3) |
| G06 | alignment | `isKnownAddressAligned` + `kMemoryAccessAlignmentBytes` (`P1:104-118`) | procedure/guard | no (sub-batch 2) |
| G07 | contiguous block count | `getVMIContiguousLoadBlockCount` (`P1:91-92`) | procedure input | no (sub-batch 2) |
| G08 | load footprint comparison | `hasNoWiderFootprintThanContiguous` (`P1:191-192`) | guard | no (sub-batch 2) |
| G09 | dist token (load/store) | `getDenseLaneStrideLoadDistToken` / `getLaneStrideStoreDistToken` / `getPointStoreDistToken` / `getScalarBroadcastLoadDistToken` (MaskInt) | procedure input | no (sub-batches 2/5) |
| G10 | all-active static mask | `isStaticAllActiveMask` (`P2:239-240`) | guard | no (sub-batch 3) |

The key schema consequence is the same as A0 §b.3: G04/G05 must be **variant keys**, not new Layer-2
rules, so static candidate uniqueness is preserved. Sub-batch 1 avoids this entirely.

### 3.3 Schema extension

The cast `VMIRuleDecl` (`Emitter:~400-417`) and `Table.gen` rows are
`(ruleId, opClass, srcBits, dstBits, srcLayout, dstLayout, packed, zeroFillSeed, gsBf16Variant,
widthRelation)` — a cast-shaped key. A memory op has **no source vreg and no width pair**; it has a
result layout plus attrs. The charter therefore adds a **parallel** memory table rather than widening
the cast key (which would invalidate the frozen cast `Table.gen`):

1. `VMIRuleOpClass` gains memory values (`GroupSlotLoad`, later `Load`, `Store`, …).
2. A new `VMIRuleMemDecl { ruleId, opClass, resultLayout, procedure }` and a second generated
   include `VMIRuleMemTable.gen.inc` emitted by `ruleemit.py` from a new `S1`.MEMORY_RULES.
3. `VMIRuleEmitStep.op` gains `"call"`; `VMIRuleEmitStep` gains `procedure`.
4. A new pattern template `OneToNVMIRuleMemOpPattern<OpTy>` that binds the memory key and calls the
   procedure; registered in place of the deleted per-op pattern.
5. `required_drive_entry` in the migration manifest gains the concrete `lowerRule_<RuleId>`
   (the tool currently literal-matches the template string, `emitpaths.py:72-74`; that pre-existing
   limitation is out of P2 scope but noted).

Nothing in (1)-(5) touches the cast `Table.gen` / `VMIRuleDecl`, so `--check-cpp-rule-table`
stays a cast-only gate until the memory table is wired.

### 3.4 Procedure-library boundary

The design §8.3 rule — "no per-op hand-written emission; the procedure library is op-independent" —
is already satisfied by `lowerGroupSlotLoadParts`/`lowerSingleGroupSlotLoad`/`lowerGroupSlotLoadSlots8`/
`lowerGroupSlotLoadSlots1` (`P1:1154-1354`) and the other `lower*Parts` procedures
(`P2:98-118`, `P2:356-368`, `P3:279-1159`, `P4:186`). P2 must **not** copy them; the rule's
`call` step invokes them. The declaration/procedure split is therefore:

- **TD data**: the memory key, the guard (`G00`), the `call` step, the phase.
- **Procedure**: the existing `lower*Parts` functions, unchanged.

### 3.5 Shadow and deletion criteria

Identical to A0 §e.3, extended to the memory scope:

1. **L3 byte diff, N>=10**: replay every in-scope case's own RUN argv in
   `-vmi-to-vpto=vmi-rule-emit=shadow`; the whole generic-form module must be byte-identical to the
   pre-deletion HEAD build. For sub-batch 1 the 11 frozen `group_slot_load` occurrences plus
   synthetic probes must be covered.
2. **Variant coverage**: sub-batch 1 has no variants (slots is a procedure input), so this is vacuous;
   from sub-batch 2 (load safety) it must reach 100%.
3. **C_fwd = 100%**: the memory legality rows from the `Support.*` queries of §1.4 must be union-covered
   by the memory rules; this needs its own pinned `hand-rows`-style manifest, because the current
   `coverage/hand-rows.pinned.json` aliases only `VMILayoutSupportCastTables.inc`.
4. **Manifest symbols**: `H_op`/`H_sym` for the scope entry must reach the same 0/0 as P1.
5. **Delete in the same commit** as the drive switch.

The **corpus gap**: the current 149-case frozen corpus is the cast-scoped set; a genuinely
memory-complete manifest needs `--shadow-freeze` re-run over a superset that includes the
memory-only lit cases (`group_slot_load` cases are present, but `stride_*`/`scatter`/
`compress_store`/`interleave_store`/`gather`/`masked_load`/`expand_load` cases are not). That
re-freeze is a prerequisite of sub-batches 3-5, not of sub-batch 1.

---

## 4. Sub-batch 1 concrete plan (rule / plan / fact / manifest)

**Rule** (to land as `MEMORY_RULES` entry and `VMIRuleMemTable.gen.inc` row):

```text
Rule("R_GSLOT_GS", op="group_slot_load", resultLayout="gs*",
     guard="getGroupSlotLoadLayoutFact", emit=("call:GroupSlotLoad",))
```

**C++ drive entry**: `lowerRule_R_GSLOT_GS(state, anchor)` →
bind result layout + `num_groups` + source group stride → `lowerGroupSlotLoadParts(...)`.
Because `VMIRuleEmitter.cpp` is included at `VMIToVPTO.cpp:62`, **before**
`VMIToVPTOPatternInternals1.cpp:65`, the drive entry needs a forward declaration of
`lowerGroupSlotLoadParts` at the top of the emitter (signature `P1:1332-1335`).

**Python plan**: `interp.bind` gains a `pto.vmi.group_slot_load` branch that reads the result
`VMIVRegType` layout/attrs and emits one `EmitStep(op="call", procedure="GroupSlotLoad")`.

**Fact**: `fact_group_slot_load_key(vreg, num_groups)` → guard + slots, mirroring
`getGroupSlotLoadSlots` (`P1:1300-1331`).

**Manifest entry** (the exact status quo of the pre-deletion tree, to land *with* the migration so
`H_op` does not transiently regress):

```json
{
  "op": "pto.vmi.group_slot_load",
  "phase": "P4",
  "owner_tu": "lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals2.cpp",
  "forbidden_symbols": ["OneToNVMIGroupSlotLoadOpPattern"],
  "forbidden_registrations": ["OneToNVMIGroupSlotLoadOpPattern"],
  "required_drive_entry": "lowerRule_R_GSLOT_GS"
}
```

**Oracle**: the `d4b59bbe46` build's `pto-test-opt` (hand-written pattern still registered) is the
pre-deletion oracle for the byte diff, exactly as A-17 used the `7147558f8` build.

---

## 5. Measured baseline (this session, `d4b59bbe46`, docs-only tree)

| Gate | Command | Result |
|---|---|---|
| generated cast table | `--check-cpp-rule-table` | **OK**, in sync (118 rules) |
| coverage | `--check-coverage --hand-rows …/hand-rows.pinned.json --phase P1` | **OK**, forwardRows=27, phaseMismatches=0, reverseRules=62 |
| candidates | `--check-candidates` | **OK**, 62 candidates / 0 ties / 278 probes |
| dispatch | `--check-dispatch` | **OK**, 13 rules / 269 probes |
| handwritten emit | `--check-no-handwritten-emit --phase P1` | **OK**, `H_op=0`, `H_sym=unknown` (no `--registry-dump`; `scopeOps=9`) |
| shadow S1 | `--shadow-run` | **OK**, bound 288/288, emittable 288/288, cases 95/95, L1/L2/L3 1.0 |
| shadow rule-emit | `--shadow-rule-emit --pto-test-opt build/tools/pto-test-opt` | **OK**, 36/36 modules byte-identical, 103/103 functions rule-emitted, whole-module-identical 103/103 |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10 --pto-test-opt …` | **OK**, entries=38, identical=380/380, deterministic=True |
| lit/vmi_new | (not re-run; docs-only change) | recorded baseline **617 / 565 / 52**, failure set name-identical (A-17 §3) |
| lit/vpto | (not re-run; docs-only change) | recorded baseline **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| e2e kernel md5 | cases absent from this worktree | recorded unchanged: gbmc-amp-dep `5603aabaa5f8d5904066a4b8af79bfe5`, truncf-amp2 `d4fc02e38f41996277e8a823b69d058a` (CANN 9.0.0) |

`H_op`/`H_sym` are **unchanged at 0 / 0** in the P1 cast scope; the P2 memory entries are not yet in the
manifest, so the memory-class `H_op` is not yet counted. After the manifest entry of section 4 lands
without the deletion, `H_op` would rise from 0 to 1 — which is why manifest + migration must be one
commit.

---

## 6. Open items / next increments

1. **Schema extension + drive path** (section 3.3/§4): `VMIRuleMemDecl`, `VMIRuleMemTable.gen.inc`,
   `OneToNVMIRuleMemOpPattern`, `lowerRule_R_GSLOT_GS`, the `call` step, and the
   `lowerGroupSlotLoadParts` forward declaration. Then delete `OneToNVMIGroupSlotLoadOpPattern`
   (`P2:13-65`) and its registration (`P7:593-618`) in the same commit.
2. **Shadow scope extension**: add the memory op set to `shadow.py` (a scope *separate* from
   `RULE_EMITTABLE_CAST_OP_NAMES`, so `--shadow-rule-emit` L1/L2 does not expect a cast-style trace
   for a procedure step) and a `bind` branch in `interp.py`. No re-freeze is needed for sub-batch 1
   (the 11 frozen occurrences already exist).
3. **Memory legality manifest**: a `--freeze-hand-rows` analogue over the `Support.*` memory queries
   of §1.4, so `C_fwd` is a real gate for the memory class.
4. **Corpus re-freeze** (sub-batches 3-5 only): include the memory-only lit cases so every op has a
   byte-level golden.
5. The pinned `VMICastConvertRules.td` skeleton is still not updated by the A-7..A-17 additions
   (A-17 §6); the P2 memory rules should likewise be authored in `S1`/the executable table first,
   and the TD skeleton reconciled in a later docs pass.

**Sub-batch 1 status.** Item 1 is landed: the memory rule path (`VMIRuleMemDecl` +
`OneToNVMIRuleGroupSlotLoadOpPattern` + the `call` step) exists, the manifest entry is in scope at
`--phase P4` (`H_op=0`), and `OneToNVMIGroupSlotLoadOpPattern` is deleted; the full evidence is in
[P2-subbatch1-group-slot-load-findings.md](P2-subbatch1-group-slot-load-findings.md).  Items 2-4
(the Python-side memory shadow scope, the memory legality manifest, and the sub-batch 3-5 corpus
re-freeze) are still open.

**Sub-batch 2a status.** The dense `pto.vmi.load` contiguous lane-stride form
(`ls2`/`ls4`, the direct `pto.vlds dist = "UNPK_B8/16/32" | "UNPK4"`
emission) is migrated: the memory rows `R_LOAD_LS2`/`R_LOAD_LS4`, the shared
`lowerLoadLaneStrideParts` procedure and the `OneToNVMIRuleLoadLaneStrideOpPattern`
drive pattern are landed and the hand-written branch is deleted; the full
evidence is in
[P2-subbatch2a-load-lane-stride-findings.md](P2-subbatch2a-load-lane-stride-findings.md).
The `pto.vmi.load` manifest entry is deliberately deferred until the whole op is
migrated, because the residual `OneToNVMILoadOpPattern` still owns forms L2-L4,
so adding the entry now would raise `H_op` from 0 to 1.

**Sub-batch 2b status.** The dense `pto.vmi.store` contiguous lane-stride form
(S1, the direct `pto.vsts dist = "PK_B16/32/64" | "PK4_B32"` emission) is
migrated: the memory rows `R_STORE_LS2`/`R_STORE_LS4`, the shared
`lowerLaneStrideStoreParts` procedure and the
`OneToNVMIRuleStoreLaneStrideOpPattern` drive pattern are landed, the residual
store physical plan is split into a shared silent `buildStorePhysicalPlan`, and
the hand-written lane-stride branch is deleted; the full evidence is in
[P2-subbatch2b-store-lane-stride-findings.md](P2-subbatch2b-store-lane-stride-findings.md).
The `pto.vmi.store` manifest entry is likewise deferred until forms S2/S3 are
migrated, because the residual `OneToNVMIStoreOpPattern` still owns them.

**Sub-batch 2c+2d status.** The direct deinterleaved pair is migrated in one
change: the dense `pto.vmi.load` direct deinterleaved d2/d4 form (L3, the
`pto.vldsx2 dist = "DINTLV_B*"` emission, plus `vdintlv` for d4) and the
dense `pto.vmi.store` direct deinterleaved d2 form (S2, the
`pto.vstsx2 dist = "INTLV_B*"` emission).  The memory rows
`R_LOAD_D2`/`R_LOAD_D4`/`R_STORE_D2`, the shared
`lowerDeinterleavedLoadParts`/`lowerDeinterleavedStoreParts` procedures, the
silent `verifyFullOrSafeReadVRegChunksSilent` read-safety gate and the two
drive patterns are landed, the hand-written deinterleaved branches are deleted,
and the `d2*`/`d4*` factor wildcard extends the layout vocabulary so a rule
owns every lane stride the deleted branch handled.  The full evidence is in
[P2-subbatch2cd-deinterleaved-pair-findings.md](P2-subbatch2cd-deinterleaved-pair-findings.md).
The `pto.vmi.load`/`pto.vmi.store` manifest entries stay deferred until the
contiguous forms (2e) are migrated, because the residual patterns still own
them.

**Sub-batch 2e status.** The dense contiguous unit-stride pair is migrated in
one change: the dense `pto.vmi.load` contiguous unit-stride form (L4, the
`pto.vlds` NORM emission, or the `pto.vldas`+`pto.vldus` stateful
unaligned stream) and the dense `pto.vmi.store` contiguous unit-stride form
(S3, the `pto.vsts`+mask emission, or the `pto.vstas`/`pto.vstus`
stateful stream).  The memory rows `R_LOAD_C`/`R_STORE_C`, the shared
`lowerContiguousLoadParts`/`lowerDenseContiguousStoreParts` procedures, the
silent `loadUsesBoundedBlock` and `verifyFullOrSafeReadVRegChunksSilent`
load gates and the two drive patterns are landed, the hand-written contiguous
branches are deleted, and the store rule reuses the shared
`buildStorePhysicalPlan` gate.  The `pto.vmi.load`/`pto.vmi.store`
manifest entries stay deferred because the load residual still owns the
bounded block / scalar BRC form (sub-batch 2f) and both residuals keep their
address-illegal fall-throughs (the store also its `deinterleaved = 4`
layout).  The full evidence is in
[P2-subbatch2e-dense-contiguous-findings.md](P2-subbatch2e-dense-contiguous-findings.md).

**Sub-batch 2f status.** The last two dense memory forms are migrated in one
change: the dense `pto.vmi.load` bounded-block / scalar BRC form (L2, the
`pto.vsldb` block read or the `pto.vlds dist = "BRC_B{8,16,32}"` scalar
broadcast) and the `pto.vmi.store` deinterleaved=4 token (the residual had
already sent it through the contiguous layout conversion).  The memory rows
`R_LOAD_B` (the first memory variant key, `bounded`) and `R_STORE_D4`, the
shared `lowerBoundedBlockLoadParts` procedure, the highest-benefit
`OneToNVMIRuleLoadBoundedOpPattern` and the `StoreContiguous` route in the
deinterleaved store pattern are landed, and the residual bounded emission is
deleted.  The `pto.vmi.load`/`pto.vmi.store` manifest entries now land: the
dense forms are complete, and the two residual pattern classes stay registered
as the sole diagnostic fall-through, so `--check-no-handwritten-emit --phase P4`
reports `H_op=2`, `H_sym=2` honestly.  The full evidence is in
[P2-subbatch2f-bounded-and-d4-findings.md](P2-subbatch2f-bounded-and-d4-findings.md).

**Sub-batch 3 status.** The three direct pointwise memory ops are migrated in
one change: `masked_load`, `gather` and `expand_load`.  Their shape preflight
requires the dense contiguous class on every port and never reads the lane
stride, so one rule per op keyed on the contiguous class token `c`
(`R_MLOAD_C`/`R_GATHER_C`/`R_EXPAND_C`) covers each op completely; the
load-safety policy, the 16-bit/32-bit gather choice, the static-all-active mask
and the expand_load static/runtime branch stay procedure inputs.  The shared
`lowerMaskedLoadParts`/`lowerGatherParts`/`lowerExpandLoadParts` procedures
and the three drive patterns are landed, the three hand-written patterns are
deleted, and the manifest entries land as fully migrated (`H_op`/`H_sym`
unchanged at 2/2, owned by the dense load/store residuals).  Every
`test/lit/vmi_new` RUN argv is byte-identical (793/793) and the synthetic probe
and rejection/warning paths are rc/stdout-identical.  The full evidence is in
[P2-subbatch3-masked-load-gather-expand-load-findings.md](P2-subbatch3-masked-load-gather-expand-load-findings.md).
