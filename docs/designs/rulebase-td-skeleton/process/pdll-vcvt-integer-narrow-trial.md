<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
-->

# Unified integer narrowing `vcvt` PDLL trial

The trial admits exactly three type pairs: `f32 -> si16`, `f16 -> si8`, and
`f16 -> ui8`. Each has seven `contiguous -> lane_stride=2` counts
`{1,2,4,8,64,128,256}` and six `deinterleaved=2 -> contiguous` counts
`{2,4,8,64,128,256}`. Explicit and absent rounding are separate patterns,
giving 78 layout rows. `TrialSignature` checks the exact source/result VMI
types and one-operand/one-result arity; no other layout or pair is admitted.

All three VMI contracts require `saturate=SAT|NOSAT`. Absent rounding maps to
`R`; explicit `R/A/F/C/Z` is forwarded. `NoRounding` gates default roots,
while explicit roots bind the `rounding` attribute. The TD record carries
`inputMaskBits`, `mergeMaskBits`, and `graphDefaultRounding` rather than making
the Python generator infer those properties from type spellings. In generated
PDL IR, the `pset_b32`, `pset_b16`, and `pset_b8` operations are visible as
physical SSA nodes. Their results feed the shared `NarrowStride*` and
`NarrowD2One` graphs. The existing `NarrowD2Two` PDLL graph retains its
`b32/b16` mask nodes and ordering for `f32 -> si16`, N=256.

The matrix script `test/lit/vmi_new/Inputs/check_vcvt_integer_narrow_trial.py`
checks the exact 78-row table and 468 runtime instances (39 type/count/layout
cells times two saturation values times absent plus five explicit rounding
values). It compares direct, legacy, and trial VPTO text, then checks trace,
mask count, conversion/merge count, and every forwarded `rnd`/`sat` value.
The final three-way run used the designated shared build at
`PTOAS-5/.work/build-recon` and reported 468/468 equality, zero failures.
The same build passed the layout-table and existing c-to-ls2/d2-to-c lit
tests (3/3). Generated `VMIPartsTrial.pdl.mlir` contains `pset_b16` and
`pset_b8` SSA producers feeding the D2-to-C conversion and merge, and a
`pset_b32` producer feeding the c-to-ls2 conversion. No value-level NPU
validation is claimed.
