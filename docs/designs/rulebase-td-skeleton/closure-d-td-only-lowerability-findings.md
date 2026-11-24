<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the License).
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN AS IS BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Closure (d): lowerability of the 9 TD-only cast records, measured pre-migration

> Authority tree: .work/upstream-port/workspaces/port-upgrade-recon
> Branch: feature/vmi-layout-solver-cost-rework.
> Read-only determination first; the only product-tree edit is a comment in
> `VMICastConvertRules.td`.  No compiler or generated-product change.

## Method

Pre-migration build: `builds/vmi-layout-solver-upstream/tools/pto-test-opt`
(tree `30c6709c9`, the last commit before the TD migration).  For each record
a minimal module exercising its exact op / element pair / source and result
layout was run through the production pipeline
`-vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment
-vmi-layout-assignment -vmi-to-vpto`, and the same probe was run against the
current build as a control.  A probe counts as lowerable only when the pass
exits 0 and leaves no `pto.vmi.` op behind.

## Determination

| record | cell | pre-migration | current | reason |
|---|---|---|---|---|
| `R_FPI_SAMEWIDTH` | fptosi 32->32 same-width | lowerable | lowerable | f32->s32 is in the fp-to-si contract |
| `R_FPI_WIDEN_DENSE` | fptosi 16->32 dense 1:1 | lowerable | lowerable | f16->s32 / bf16->s32 contract; `vmi_to_vpto_fptosi_widen_dense_1to1.pto` |
| `R_SWC_IDENTITY` | same-width-cast identity | lowerable | lowerable | bf16<->f16 same-width contract; `vmi_to_vpto_vcvt_*_same_width.pto` |
| `R_XF_16_16_C_C` | extf bf16->f16 c()->c() | lowerable | lowerable | bf16<->f16 same-width contract |
| `R_XF_8_32_LS4_C_ANY` | extf f8->f32 ls(4)->c() any-chunk | lowerable | lowerable | DenseFP8 f8->f32 path (one `vcvt` per part) |
| `R_FPI_WIDEN_FACTOR` | fptosi 8->16 | not lowerable | not lowerable | no f8->si16 contract (`lookupVMIFpToSiContract`) |
| `R_FPI_NARROW_4X` | fptosi 32->8 | not lowerable | not lowerable | no f32->si8 contract |
| `R_XF_8_16_D2_D4` | extf 8->16 d(2)->d(4) | not lowerable | not lowerable | no 8->16 fp-to-fp contract (`lookupVMIFpToFpContract` rejects srcBits != dstBits) |
| `R_XF_8_16_LS2_C_ANY` | extf 8->16 ls(2)->c() any-chunk | not lowerable | not lowerable | same missing 8->16 contract |

The non-lowerable probes fail the verifier or the conversion with the same
message in the pre-migration and current builds, e.g.
`'pto.vmi.fptosi' op unsupported fp-to-si conversion element type pair` and
`'pto.vmi.vcvt' op unsupported packed fp-to-fp conversion element type pair`.

The contract whitelists that decide this live in
`lib/PTO/IR/VMI/VMIHelpers.cpp`: fp-to-si is f32->s32, f32->s16, f16->s32,
f16->s16, f16->s8, bf16->s32; fp-to-fp is bf16<->f16 plus the packed
f4x2<->bf16x2 pair.  Nothing in the 9 is 8->16 in either direction.

## Disposition

* Group (a), the five lowerable cells, is a real gap: a product-changing batch
  should add the executable `VMIEmitRule` row for each and a lit/probe case,
  then update the frozen manifests.  This was not attempted here because it
  changes `VMIRuleTable.gen.inc` and must re-run every gate; it is the precise
  remaining item.
* Group (b), the four non-lowerable cells, were never emitters.  The
  `VMICastConvertRules.td` header no longer presents the nine as an allow-list
  of pending emitters; it records group (b) as coverage/solver-only records and
  so, per the closure instruction, removes that misleading form.

## Evidence

* The `.td` edit is a comment only: the 32 generated `.gen.inc` products are
  byte-identical (aggregate md5 `e7d80e83b8ece60636b775bb8a0d793b`;
  `VMIRuleTable.gen.inc` `28ff3624...`; `VMIRuleMemTable.gen.inc` `f341202a...`).
* CLI checks unchanged: td-legality 313/313 + 45/45, candidates 127 / 0 ties /
  0 duplicate keys, dispatch 13/269.
* lit is unchanged by construction, because the generated products are.
