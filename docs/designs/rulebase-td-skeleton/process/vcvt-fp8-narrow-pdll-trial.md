<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# FP8/HiF8 narrowing PDLL trial

The opt-in `-vmi-to-vpto=vmi-parts-trial=true` path has five physical graphs
for f32 contiguous to FP8/HiF8 lane-stride 4, and f16/bf16 contiguous to
FP8 or f16 contiguous to HiF8 lane-stride 2. The graphs cover N=1, 2, 4,
8, 64, 128, and 256. The TD table contains 224 rows, with explicit legal
rounding modes and independent default-rounding rows. Both `SAT` and
`NOSAT` use each row, yielding 448 exercised cells.

The source/result and rounding domain is the intersection of the unified
and physical contracts documented in `vcvt-fp8-narrow-exact-matrix.md`.
The default is `R` for FP8 and `A` for HiF8. Explicit rounding is matched
by its literal root attribute; an omitted attribute takes only the default
row. `LegalSaturate` requires an explicit `SAT` or `NOSAT` attribute.

From this worktree, the focused validation is:

```sh
ninja -C <build> -j16 pto-test-opt PTO_VMIPartsTrialLayoutGen
python3 test/lit/vmi_new/Inputs/check_pdll_layout_table.py \
  <build>/lib/PTO/Transforms/VMIPartsTrialLayouts.json
python3 test/lit/vmi_new/Inputs/check_vcvt_fp8_narrow_trial.py \
  <build>/tools/pto-test-opt/pto-test-opt \
  <build>/lib/PTO/Transforms/VMIPartsTrialLayouts.json
```

On 2026-10-13, the build and both checks passed with the designated
`build-recon` tree. The FP8 check compared complete VPTO output bytes for
all 448 cells against the registered legacy pipeline, checked the five
distinct trial trace labels and physical attributes, and rejected seven
invalid type/rounding combinations without a trial trace. It also passed
two live-consumer programs, f32 to f8E4M3FN and f16 to HiF8, each feeding
the existing `pto.vmi.store` op. Both lowered through a complete pass with
no residual `pto.vmi.*` op or `unrealized_conversion_cast`, and matched the
legacy VPTO bytes.

The unified `pto.vmi.vstore` is a separate integration limit for a direct
trial pass. A direct input containing an FP8 narrowing conversion feeding
`pto.vmi.vstore` reports `VMI-RESIDUAL-OP` and leaves a `pto.vmi.pack`
materialization, even with a constant-zero or aligned dynamic offset.
The same standalone unified store fails without the trial graph; running
`-vmi-lower-unified-to-legacy` first resolves that store but also rewrites
the conversion root, so it cannot test this PDLL match. The live-consumer
checks therefore use `pto.vmi.store`, which the direct pass supports.
This trial does not establish simulator/NPU numerical behavior.

Focused lit validation also passed for the FP8 matrix, PDLL layout table,
neighboring FP4 matrix, and neighboring integer narrowing matrix (4/4).
The changed-code checker against `6057dfe74` reported zero errors and
warnings for tracked changes, and `git diff --check` passed. The checker
does not inspect newly created untracked files.
