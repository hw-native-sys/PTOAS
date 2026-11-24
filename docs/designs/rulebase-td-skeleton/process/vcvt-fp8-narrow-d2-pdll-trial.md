<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# FP8/HiF8 deinterleaved narrowing PDLL trial

This opt-in batch adds f32 `d2->ls2` and f16/bf16 `d2->c` narrowing for
N=2/4/8/64/128/256. It covers f32/f16 to f8E4M3FN, f8E5M2, or HiF8,
and bf16 to the two FP8 types. `bf16->HiF8` and N1 are excluded because
the registered legacy path cannot produce complete VPTO for those cells.
The 192 TD rows enumerate every mode in the unified/physical intersection:
f32->FP8 `R/A/H/Z`, f16/bf16->FP8 `R/A/Z`, f32/f16->HiF8 `A/H`, plus
an independent omitted-rounding row per type/N. Both `SAT` and `NOSAT`
bind from the root. Thus the exercised matrix has 384 cells.

The graphs are explicit PDLL SSA, including `pset`, `vcvt`, `vor`, and
`pto.vmi.pack`. The f16/bf16 rows reuse the existing `NarrowD2One` graph:
source parts 0/1 feed `EVEN/ODD` and a b8-mask `vor`. New shared
`FP8NarrowP0P2One/Two` graphs handle f32. For N2..128, source parts 0/1
feed `P0/P2` and one b8-mask merge. For N256, parts 0/2 and 1/3 form two
ordered merge groups; the second b8 mask is created after the first merge
to reproduce the legacy operation order. All conversions share one input
mask (b32 for f32, b16 for f16/bf16). The graph parameterizes the FP8
type, explicit/default rounding, and saturation; no type-specific C++
physical-op builder was added.

## Reproduce

From the authority worktree, using the designated `build-recon` tree:

```sh
ninja -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon \
  -j16 pto-test-opt PTO_VMIPartsTrialLayoutGen
python3 test/lit/vmi_new/Inputs/check_vcvt_fp8_narrow_d2_trial.py \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/lib/PTO/Transforms/VMIPartsTrialLayouts.json
```

On 2026-10-13 the build exited 0. The focused script passed all 192 row
checks and all 384 complete VPTO byte comparisons against
`-vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment
-vmi-layout-assignment -vmi-to-vpto -verify-each`. It also checked the
trial trace, exact source-part ports, part attributes, input/merge-mask
order and SSA operands, 11 invalid type/attribute/shape cases, and two
live `pto.vmi.store` consumers (f32->f8E4M3FN and f16->HiF8). No residual
VMI operation or unrealized cast remains in those consumers. The initial
FP8 c->ls4/ls2 matrix and PDLL layout-table lit tests also pass.
The three neighboring lit matrices (FP4, integer narrowing, and integer
widening) pass as well: six focused lit tests passed in total. The changed
code checker against `HEAD` reported 6 tracked files, zero errors and
zero warnings; `git diff --check` passed. The checker does not inspect the
new untracked test and process files, which were reviewed and Python
compiled separately.

The raw unified `pto.vmi.vstore` consumer remains a separate direct-pass
limitation; these integration tests use the existing legacy
`pto.vmi.store` consumer so the unified `vcvt` root remains eligible for
the trial graph. This is compiler IR equivalence, not simulator/NPU
numerical validation. The default lowering, ODS/verifier, and allocator
were not modified for this batch.
