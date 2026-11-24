<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
-->

# FP4 dense vcvt PDLL trial

This record covers only the opt-in `vmi-parts-trial=true` path. The default
allocator and lowering behavior are unchanged.

## Contract and generated rows

- `lib/PTO/IR/VMI/VMIHelpers.cpp` and `lib/PTO/IR/VMI/VMICvt.cpp` accept only
  `bf16x2 <-> f4E1M2x2/f4E2M1x2` in this family. Narrowing accepts absent
  rounding (physical `R`) or explicit `R/A/F/Z/C`, without saturation.
  Widening accepts neither rounding nor saturation.
- `VMICvtTrialPatterns.td` uses `defm` for the two FP4 formats, seven counts
  `1/2/4/8/64/128/256`, and six dense layout relations. There are 126 PDLL
  rows: each of 42 narrowing type/layout signatures has mutually exclusive
  `_Explicit` and `_Default` matches, and there are 42 widening signatures.
- The generated `VMIPartsTrialLayouts.json` has 126 FP4 rows but only 84
  distinct source/result layout signatures. It omits the rounding predicate,
  so it is a projection for checks, not an allocator-ready candidate table.

| Source layout -> result layout | N=1 | Middle counts | N=256 |
| --- | --- | --- | --- |
| narrow `c -> ls4` | 1 -> 1, P0 | N128: 2 -> 2; otherwise 1 -> 1 | 4 -> 4, P0 per chunk |
| narrow `d2 -> ls2` | 1 -> 1, P0 | 2 -> 1, P0/P2 then OR | 4 -> 2, (src0,src2) and (src1,src3) |
| narrow `d4 -> c` | 1 -> 1, P0 | N2: 2 -> 1; N>=4: 4 -> 1 | 4 -> 1, P0..P3 then OR |
| widen `ls4 -> c` | 1 -> 1, P0 | N128: 2 -> 2; otherwise 1 -> 1 | 4 -> 4, P0 per chunk |
| widen `c -> d4` | 1 -> 1, P0 | N2: 1 -> 2; N>=4: 1 -> 4 | 1 -> 4, P0..P3 |
| widen `ls2 -> d2` | 1 -> 1, P0 | 1 -> 2, P0/P2 | 2 -> 4, P0 src0/src1; P2 src0/src1 |

## Validation

From this worktree, after `ninja -j16 -C
/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
pto-test-opt`, run:

    python3 test/lit/vmi_new/Inputs/check_vcvt_fp4_trial.py \
      /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt \
      /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/lib/PTO/Transforms/VMIPartsTrialLayouts.json

Observed: `checked 126 FP4 rows, 294 physical graphs, 12 legacy byte
comparisons`. Each graph uses a real `pto.vmi.vcvt` root, returns its result,
and passes trial lowering with `-verify-each`. The test verifies physical
source/result arity, `vcvt` source chunk and `part`, `rnd` propagation/default,
bitcasts, `vor` SSA inputs, and final return grouping. N=1 and N=256 are
included. The 12 legacy comparisons are the two formats times N=2/4/8/64/128/256
for `ls2 -> d2`; their VPTO output is byte-identical to trial.

Direct `-vmi-to-vpto -verify-each` leaves all 84 distinct FP4 signatures
unconverted. Legacy `-vmi-lower-unified-to-legacy -vmi-to-vpto -verify-each`
fully lowers only those 12 `ls2 -> d2` signatures; N=1 and the other five
relations remain residual. These observations are for the bare returned
`vcvt` graph; surrounding stores or layout assignment may choose a different
path. The remaining forms have no legacy byte-equivalence claim.

The two focused lit files `vmi_to_vpto_vcvt_fp4_matrix_trial.pto` and
`vmi_pdll_layout_table.pto` pass together (2/2). Group slots and the
layout-assignment spine are outside this trial.
