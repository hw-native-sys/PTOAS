<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P5: remaining Layer-2 inventory and sub-batch charter

> Status: **charter + first sub-batch landed**.  This document inventories the
> remaining hand-written Layer-2 emit patterns after P1 (cast), P2 (memory),
> P3 (mask) and P4 (merge/interleave + mask binary), selects the sub-batch
> order, and records the Gen A boundary.  It is the P5 counterpart of the
> [P2 charter](P2-memory-inventory-and-charter.md).
>
> Authoritative tree: `.work/upstream-port/workspaces/port-upgrade-recon`,
> branch `feature/vmi-layout-solver-cost-rework`, base `096b8882b` (the P4 b2
> commit), first P5 sub-batch recorded in
> [P5-subbatch1-reduce-add-findings.md](P5-subbatch1-reduce-add-findings.md).

Aliases reused from A0/P2: `P0` = VMIToVPTOPatternInternals0.cpp, `P1` = ...1.cpp,
`P4` = ...4.cpp, `P5` = ...5.cpp, `P7` = ...7.cpp, `MaskInt` =
VMIToVPTOMaskInternals.cpp, `S1` = tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py,
`Emitter` = lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp, `Table.gen` =
lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc.

---

## 0. Scope

P5 is the design doc section 7.1 `P5 其它 group` row broadened by the
maintainer's round-7 task to every remaining Layer-2 hand-written emit path
outside the excluded Layer-1 `pto.vmi.vcvt`.  After the group_reduce sub-batch
the manifest has 79 scope ops; 77 are migrated and 2 (`load`/`store`) keep a
documented diagnostic fall-through.  **Every remaining Layer-2 hand-written
emit path in scope is now migrated**; the only in-scope hand-written emit left
is the dead, unregistered `OneToNVMIShiftOpPattern` struct (section 1.1) and
the two documented dense load/store residuals.  The round-7 count of 12 classes
/ 25 instantiations is fully covered by sub-batch 8 (four classes / eleven
instantiations), sub-batch 9 (seven classes / eight instantiations) and
sub-batch 10 (group_reduce, one class / six instantiations); the round-7 task
folds carry-output and carry-input into one `carry` class, while the inventory
tables keep `OneToNVMICarryOutputOpPattern` and
`OneToNVMICarryInputOpPattern` apart.

## 1. Inventory (measured at `096b8882b`)

Anchor = pattern class start line in the owner TU; insts = registered op
instantiations.  `P5` = the family label used in the round-7 task.

### 1.1 elementwise / arithmetic (`P5` elementwise)

| pattern class | owner | anchor | insts | ops |
|---|---|---|---:|---|
| `OneToNVMIShiftOpPattern` **(dead, unregistered)** | P4 | 312 | 0 | superseded by `OneToNUnifiedMaskedOpPattern<VMIVshlOp/VMIVshrOp>` (P7:762); no manifest entry |
| `OneToNVMIVecScalarOpPattern` (migrated, P5 b8) | P4 | -- | 6 | `adds`/`muls`/`maxs`/`mins`/`shls`/`shrs` |
| `OneToNVMICarryOutputOpPattern` (migrated, P5 b8) | P4 | -- | 2 | `vaddc`/`vsubc` |
| `OneToNVMICarryInputOpPattern` (migrated, P5 b8) | P4 | -- | 2 | `vaddcs`/`vsubcs` |
| `OneToNVMIVmullOpPattern` (migrated, P5 b8) | P4 | -- | 1 | `vmull` |
| `OneToNVMIVexpdifOpPattern` (migrated, P5 b9) | P4 | -- | 1 | `vexpdif` |
| `OneToNVMIUnaryOpPattern` (migrated, P5 b9) | P4 | -- | 1 | `vnot` (mask) |
| `OneToNVMICmpOpPattern` (migrated, P5 b9) | P4 | -- | 2 | `cmpf`/`cmpi` |
| `OneToNVMISelectOpPattern` (migrated, P5 b9) | P4 | -- | 1 | `vsel` |
| `OneToNVMIVselrOpPattern` (migrated, P5 b9) | P4 | -- | 1 | `vselr` |
| `OneToNVMIActivePrefixIndexOpPattern` (migrated, P5 b9) | P4 | -- | 1 | `active_prefix_index` |
| `OneToNVMICompressOpPattern` (migrated, P5 b9) | P4 | -- | 1 | `compress` |

### 1.2 reduction / group (`P5` reduce* / group_reduce / broadcast)

| pattern class | owner | anchor | insts | ops |
|---|---|---|---:|---|
| `OneToNVMIGroupReduceOpPattern` (migrated, P5 b10) | P5 | -- | 6 | `group_reduce_{addf,addi,maxi,maxf,mini,minf}` |
| `OneToNVMIGroupBroadcastOpPattern` (migrated, P5 b3) | P5 | -- | 1 | `group_broadcast` |
| `OneToNVMIReduceMinMaxOpPattern` (migrated, P5 b2) | P5 | -- | 4 | `reduce_{maxf,minf,maxi,mini}` |
| `OneToNVMIVdhistOpPattern` (migrated, P5 b4) | P5 | -- | 1 | `vdhist` |
| `OneToNVMIVchistOpPattern` (migrated, P5 b4) | P5 | -- | 1 | `vchist` |
| `OneToNVMIReduceAddIOpPattern` (migrated) | P4 | -- | 1 | `reduce_addi` |
| `OneToNVMIReduceAddFOpPattern` (migrated) | P4 | -- | 1 | `reduce_addf` |

### 1.3 structural / layout (`P5` spine / fused)

| pattern class | owner | anchor | insts | ops |
|---|---|---|---:|---|
| `OneToNVMIEnsureLayoutOpPattern` (migrated, P5 b5) | P0 | -- | 1 | `ensure_layout` |
| `OneToNVMIBroadcastOpPattern` (migrated, P5 b5) | P0 | -- | 1 | scalar `vbrc` |
| `OneToNVMIIotaOpPattern` (migrated, P5 b7) | P0 | -- | 2 | `iota`/`group_iota` |
| `OneToNVMIConstantOpPattern` (migrated, P5 b6) | P0 | -- | 1 | `vci` |
| `OneToNVMIPackOpPattern` (migrated, P5 b6) | MaskInt | -- | 1 | `vpack` |
| `OneToNVMIUnpackOpPattern` (migrated, P5 b6) | MaskInt | -- | 1 | `vunpack` |
| `OneToNVMIChannelSplitOpPattern` (migrated, P5 b5) | P7 | -- | 1 | `channel_split` |
| `OneToNVMIChannelMergeOpPattern` (migrated, P5 b5) | P7 | -- | 1 | `channel_merge` |
| `OneToNVMIShuffleOpPattern` (migrated, P5 b7) | P7 | -- | 1 | `vshuffle` |

### 1.4 excluded / residual (not P5)

| pattern class | reason |
|---|---|
| `OneToNVMIVUnzipOpPattern`, `OneToNVMIVZipOpPattern` (P10) | `manifest.excluded`; design doc 7.5 keeps them |
| `OneToNVMILoadOpPattern` (P1), `OneToNVMIStoreOpPattern` (P2) | the two P2 dense residuals; the design-change issue in the round-7 task |

## 2. Sub-batch order

1. **reduce_addi / reduce_addf** -- landed (P5 b1).  Chosen first because both
   op classes are dedicated, their whole emission already lives in the
   op-independent `buildReduceAddPhysicalPlan` / `lowerReduceAddParts`
   helpers, and their static key is the bare `*` wildcard with no layout,
   variant, or load-safety axis.
2. **reduce_maxf / maxi / minf / mini** -- landed (P5 b2).  One shared
   `OneToNVMIReduceMinMaxOpPattern` template with four instantiations; its body
   moves untouched into `VMIReduceMinMaxLowering`.  The `reduce_*` family is
   now fully migrated.
3. **group_broadcast** -- landed (P5 b3).  Single-instance delegate into the
   shared `lowerGroupBroadcastParts`; the op has real frozen-corpus coverage
   (17 lit files, 7 golden bind files).
4. **vdhist / vchist** -- landed (P5 b4).  The two smallest delegates into the
   existing shared template `lowerVMIHistogramToVPTO`; same bare-`*` shape, and
   both have real frozen-corpus coverage (13 + 8 lit files).
5. **ensure_layout / broadcast / channel_split / channel_merge** -- landed
   (P5 b5).  Single-instance structural patterns, one shared procedure each.
6. **pack / unpack / constant** -- landed (P5 b6).  Three single-instance
   structural patterns with one shared procedure each; pack and unpack are
   identity forwardings and constant materializes one splat vdup per result.
7. **iota / group_iota / shuffle** -- landed (P5 b7).  The iota template (two
   instantiations) and the single shuffle pattern became one shared lowering
   each; `R_IOTA_S` and `R_SHUFFLE_S` are the sole emitters.  The structural
   family is now fully migrated.
8. **vec_scalar / carry-output / carry-input / vmull** -- landed (P5 b8).  The
   shared `VMIVecScalarLowering<SourceOp, TargetOp>` (six instantiations),
   `VMICarryOutputLowering` / `VMICarryInputLowering` (two each) and
   `VMIVmullLowering` are the sole emitters; 11 of the 19 elementwise
   instantiations are now migrated.
9. **elementwise/arithmetic remainder** (vexpdif / unary / cmp / select /
   vselr / active_prefix_index / compress) -- landed (P5 b9).  The shared
   unary and cmp templates and the five single-op patterns became one shared
   lowering each; the elementwise family is now fully migrated.
10. **group_reduce** -- landed (P5 b10).  The shared
    `VMIGroupReduceLowering<OpTy, GroupReduceOpTy, RowReduceOpTy, CombineOpTy>`
    template is the sole emitter for the six instantiations; the inline
    decision tree (`classifyGroupReduceLoweringPlan`) and every plan body move
    unchanged.  Every registered Layer-2 hand-written emit path in scope is now
    migrated.

## 3. Gen A boundary

Gen A (design doc section 4.1: generate the `VMILayoutSupport*.inc` legality
and cost tables, and assert the generated `enumerateCandidates` matches the
hand-written tables) is **not started** in this sub-batch.  The rulebase's
declarative side today is the executable `S1_RULES` / `MEMORY_RULES` tables
plus the generated `VMIRuleTable.gen.inc` / `VMIRuleMemTable.gen.inc`
emission keys; the legality/cost carriers remain
`lib/PTO/Transforms/VMI/VMILayoutSupport*.inc`.  Extending the generator to
emit (or byte-diff) those tables is the remaining Gen A task.

## 4. Per-sub-batch acceptance (unchanged from P2/P3/P4)

Corpus A/B first segment byte-identical; golden bind/lower probes
(`=shadow`) identical; synthetic hit/rejection probes with rc/diagnostic
equality and `status=hit`; the three shadow gates unchanged; generated tables
in sync; lit/vmi_new and lit/vpto failure sets name-identical; changed-code
compliance 0/0; the hand-written pattern and its registration deleted in the
same commit; one commit per sub-batch.
