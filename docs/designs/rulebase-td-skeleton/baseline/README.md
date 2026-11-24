<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# P1 equivalence baseline — four-arm lit/vmi_new gate (N4)

This directory is the **archived baseline referenced by `E_equiv`** in the
design doc (sections 7.2, 7.5, 8.4). Before this archive existed, the baseline
numbers lived only in the external design log §19.174, so `E_equiv` had no
in-tree oracle.

## Provenance

| Fact | Value |
|---|---|
| Measurement | `~/ptmp/four_arm_verdict/` (measurement + attribution only; no commit) |
| Source tree | `.work/upstream-port/workspaces/port-upgrade-recon` |
| Baseline commit (Tn) | **9e4e8b6ab** (branch `feature/vmi-layout-solver-upstream-b9da12032` at measurement time; ancestor of the design anchor commit `30ade73a3`) |
| Gate | `llvm-lit -j 8 lit/vmi_new`, run from `$BUILD/test` |
| Baseline result | **617 discovered / 573 passed / 44 failed** |
| Baseline `libPTOASCompiler.so` md5 | `1e43c859f13d5cc4d0beb96b37ab2b2a` |
| Baseline `pto-test-opt` sha256 | `594be2ddc342caeae6d49bf33a4023418c49b31db75d5fb81f270a2293e793b3` |
| Baseline `libPTOASCompiler.so` sha256 | `b75de936c8b744cafebc34de381e8f9a4884847dc497f787a93f4e81bb2e10bb` |

Four-arm control (same gate, each arm a full rebuild; `Tn` = baseline,
`TP` = baseline + candidate3b, `Dn` = delete-total, `DP` = both):

```text
Tn baseline           = 617 / 573 / 44   (this archive)
TP baseline + patch   = 617 / 573 / 44   (patch is a strict no-op on Tn)
Dn delete-total       = 617 / 564 / 53   (Tn->Dn NEW=13 FIXED=4)
DP delete-total+patch = 617 / 565 / 52   (Dn->DP NEW=0 FIXED=1)
```

## Files

| File | Content |
|---|---|
| `lit-vmi_new-Tn.fails.txt` | the 44 baseline failures (the set `E_equiv` must not grow) |
| `setdiff_Tn_Dn.txt` | Tn -> Dn set diff (13 NEW / 4 FIXED) |
| `attribution_Dn.txt` | per-test Dn failure attribution |
| `four_arm_verdict.SUMMARY.md` | full four-arm verdict writeup |
| `four_arm_verdict.result.json` | machine-readable per-test four-arm results |

## How `E_equiv` uses it

Design doc 8.4 defines `E_equiv = 1` iff golden lit is green AND
`--check-drift` is green AND the assign/lower IR is **byte-identical to this
baseline** AND `compute_y1` does not regress. Concretely the gate re-runs the
lit/vmi_new suite from this directory's tree state and requires:

1. discovered count = 617 (test set unchanged);
2. the failure set is a subset of `lit-vmi_new-Tn.fails.txt` (no new failures),
   and `compute_y1_to_fp8_fp16_vmi_opt.pto` (a baseline failure) does not
   regress;
3. assign/lower IR for the frozen corpus is byte-identical to the recorded
   baseline hashes in the design log / phase record.

The baseline is pinned at 9e4e8b6ab, which is an ancestor of the design anchor
commit 30ade73a3, so it is reproducible from this tree with
`git checkout 9e4e8b6ab`. If a later phase intentionally fixes a baseline
failure, the change must update this archive in the same commit and record the
new set.
