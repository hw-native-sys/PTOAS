<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# G1 backfill, round 3 — state and remaining work

State at commit 06e0b14bf: requirements 178 (VMIEmitRule 132, VMIMemoryRule 44,
DIAG 2), gap 3067, detail 2515, workaround 508, design-gaps 3068; all three
gates green.  The probe worktree/build are back at clean HEAD 4da839ce4.

## Branch (force-true)

19 of the 75 unprobed emitter branch signatures were probed and all 19 turned
E4 red; 93 signature-shared records followed.  56 signatures remain:

BRANCH:R_XF_8_32_LS4_C#4
BRANCH:R_TF_32_8_C_LS4#1
BRANCH:R_TF_32_8_C_LS4#2
BRANCH:R_TF_32_8_C_LS4#3
BRANCH:R_TF_32_8_C_LS4#4
BRANCH:R_TF_BF16X2_F4_D2_LS2#1
BRANCH:R_TF_BF16X2_F4_D2_LS2#2
BRANCH:R_TF_BF16X2_F4_D2_LS2#3
BRANCH:R_TF_BF16X2_F4_D2_LS2#5
BRANCH:R_TF_BF16X2_F4_D2_LS2#7
BRANCH:R_TF_BF16X2_F4_D2_LS2#9
BRANCH:R_TF_BF16X2_F4_D2_LS2#10
BRANCH:R_XF_16_32_GS#1
BRANCH:R_XF_16_32_GS#2
BRANCH:R_XF_16_32_GS#3
BRANCH:R_TF_32_16_GS#1
BRANCH:R_TF_32_16_GS#2
BRANCH:R_TF_32_16_GS#3
BRANCH:R_TF_BF16_F32_GS#1
BRANCH:R_TF_BF16_F32_GS#2
BRANCH:R_TF_BF16_F32_GS#4
BRANCH:R_TI_32_16_C_LS2#1
BRANCH:R_TI_32_16_C_LS2#2
BRANCH:R_TI_32_16_C_LS2#1
BRANCH:R_TI_32_16_D2_C#1
BRANCH:R_TI_16_8_GS#2
BRANCH:R_TI_16_8_GS#3
BRANCH:R_TI_16_8_GS#4
BRANCH:R_TI_16_8_GS#5
BRANCH:R_TI_16_8_GS#7
BRANCH:R_TI_16_8_GS#8
BRANCH:R_TI_16_8_GS#9
BRANCH:R_TI_16_8_GS#10
BRANCH:R_TI_16_8_GS#12
BRANCH:R_XU_16_32_LS2_C#1
BRANCH:R_XU_16_32_C_D2#1
BRANCH:R_XU_16_32_C_D2#4
BRANCH:R_XU_8_32_GS#1
BRANCH:R_XU_8_32_GS#2
BRANCH:R_XU_8_32_GS#3
BRANCH:R_XU_8_32_GS#5
BRANCH:R_XU_8_32_GS#6
BRANCH:R_XU_8_32_GS#7
BRANCH:R_XI_16_32_LS2_C#1
BRANCH:R_XI_16_32_LS2_C#2
BRANCH:R_XI_16_32_D2_D4#1
BRANCH:R_XI_16_32_D2_D4#2
BRANCH:R_XI_16_32_D2_D4#4
BRANCH:R_XI_16_32_GS#2
BRANCH:R_XI_16_32_GS#3
BRANCH:R_XI_16_32_GS#4
BRANCH:R_XI_16_32_GS#5
BRANCH:R_XI_16_32_GS#7
BRANCH:R_FPI_SAMEWIDTH#1
BRANCH:R_FPI_SAMEWIDTH#3
BRANCH:R_FPI_SAMEWIDTH#5

The 23 round-2 force-false representatives below were no-ops and can be
re-probed with force-true if their guards should also be certified:

BRANCH:R_BC_EQWIDTH#1
BRANCH:R_BC_EQWIDTH#3
BRANCH:R_BC_WIDENING_C#1
BRANCH:R_BC_WIDENING_C#3
BRANCH:R_FPI_SAMEWIDTH#4
BRANCH:R_FS_16_8_D2_C#1
BRANCH:R_SF_32_32_SAME#2
BRANCH:R_TF_16_8_D4_D2#11
BRANCH:R_TF_16_8_D4_D2#4
BRANCH:R_TF_32_16_D4_C#7
BRANCH:R_TF_32_16_GS#4
BRANCH:R_TF_32_8_C_LS4#5
BRANCH:R_TF_BF16_F32_GS#5
BRANCH:R_TI_16_8_GS#1
BRANCH:R_TI_16_8_GS#11
BRANCH:R_TI_16_8_GS#6
BRANCH:R_XF_8_32_LS4_C#1
BRANCH:R_XF_BF16_F32_CC#3
BRANCH:R_XI_16_32_GS#1
BRANCH:R_XI_16_32_GS#6
BRANCH:R_XU_16_32_C_D2#2
BRANCH:R_XU_16_32_GS#4
BRANCH:R_XU_16_32_LS2_C#2

Continuation (one run per item, then the sharing and ledger steps):

    .venv/bin/python tools/vmi-rulegen/vmi-rulegen \
      --probe-item <ID> --probe-variant force-true \
      --probe-worktree <wt> --probe-build <build> --probe-lit <llvm-lit>
    .venv/bin/python tools/vmi-rulegen/vmi-rulegen --share-branch-signatures
    .venv/bin/python tools/vmi-rulegen/vmi-rulegen --classify-evidence
    .venv/bin/python tools/vmi-rulegen/vmi-rulegen --project-registries
    .venv/bin/python tools/vmi-rulegen/vmi-rulegen --check-classification \
      --check-registries --check-escape-budget

## Memory

All 31 tested VMIMemoryRule handlers were probed (25 E4-red, 6 green).  The 7
handlers whose rules have no tree test stay gap/needs-test by contract:
LoadDenseFallback, LoadLaneStride, MaskedLoad, Pack, ReduceAdd, ReduceMinMax,
Unpack.

## DIAG

The G0 extraction now scans the full diagnostic statement.  The 10 diagnostics
below have a unique first source literal that already appears in a lit file;
they still need an explicit negative lit case before the mutation can bind:

DIAG:lib/PTO/Transforms/VMIToVPTO/VMIToVPTOConversionInternals.cpp:520
DIAG:lib/PTO/Transforms/VMIToVPTO/VMIToVPTOMaskInternals.cpp:1543
DIAG:lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals0.cpp:521
DIAG:lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp:942
DIAG:lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals8.cpp:180
DIAG:lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals8.cpp:280
DIAG:lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals8.cpp:291
DIAG:lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals8.cpp:530
DIAG:lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals8.cpp:1126
DIAG:lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals8.cpp:1243

The remaining 591 diagnostics stay gap/needs-negative-lit: a green mutation
means no negative lit case checks their message, and the item must not be
downgraded to a detail on that basis.
