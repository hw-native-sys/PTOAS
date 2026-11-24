<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# FP8/HiF8 widening trial integration

The [133-cell audit](vcvt-fp8-uncovered-layout-audit.md) found legacy-only
`pto.vmi.vcvt` from seven FP8/HiF8 source spellings to `f32`. All 133 now
have opt-in TD roots and fixed PDLL graphs in
[`VMICvtTrialPatterns.td`](../../../../lib/PTO/Transforms/VMIToVPTO/VMICvtTrialPatterns.td)
and [`VMIParts4Trial.pdll`](../../../../lib/PTO/Transforms/VMIToVPTO/VMIParts4Trial.pdll).
The four source-spelling groups create 76 TD roots and 133 layout table rows.
Every root rejects optional `rounding`, `saturate`, and `pmode` attributes.

| Layout relation | N | Cells | Graphs | Physical shape |
| --- | --- | ---: | --- | --- |
| `c->c` | 1/2/4/8/64/128/256 | 49 | `WidenFP8CCOne/Two/Four` | 8-to-16-to-32 `vzunpack` selections, then `P0` conversions |
| `c->d2` | 2/4/8/64/128 | 35 | `WidenFP8CD2Two` | 8-to-16 `vzunpack`, then shared-source `P0,P2` |
| `ls2->c` | 1/2/4/8/64/128/256 | 49 | `WidenFP8LS2One/Two/Four` | `vpack LOWER`; N256 also packs `HIGHER`, merges with `vor`, then extracts four parts |

The graph bodies contain ordered `vbitcast`, `vzunpack`, `vpack`, `vor`,
mask, and `vcvt` operations. N128 and N256 explicitly select `(0,0)`,
`(0,1)`, `(1,0)`, `(1,1)` where needed. These are named PDLL rewrites
selected by TD records; they are not per-source C++ builders.

From the worktree root, the verification commands were:

```sh
ninja -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon pto-test-opt
/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/llvm-lit -sv \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/test/lit/vmi_new/vmi_to_vpto_vcvt_fp8_cc_one_trial.pto \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/test/lit/vmi_new/vmi_to_vpto_vcvt_fp8_cd2_two_trial.pto \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/test/lit/vmi_new/vmi_to_vpto_vcvt_fp8_ls2_matrix_trial.pto
```

The build and focused lit exited 0; lit reported 3/3 passed. Each test
requires one exact `[VMIPartsTrial]` trace and complete legacy/trial VPTO
byte equality for every source/count cell. They also inspect physical
operation order, parts, masks, and rejected root boundaries. Thus a
successful C++ fallback cannot satisfy the tests. The layout projection
contains 2,439 entries after these 133 additions. This evidence is for
pre-assigned layouts and compiler IR; numerical/device execution and
allocator-selected layout candidates are not established by it.
