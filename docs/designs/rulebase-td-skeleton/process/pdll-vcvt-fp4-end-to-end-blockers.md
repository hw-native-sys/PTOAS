<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
-->

# FP4 vcvt end-to-end blockers

The opt-in FP4 PDLL trial converts a unified `pto.vmi.vcvt` from
`f4E1M2x2` (contiguous, lane stride 4) to contiguous `bf16x2`. The existing
end-to-end lit case still fails for two independent reasons. These observations
use the `pto-test-opt` built at `.work/build-recon` and the input
`test/lit/vmi_new/vmi_to_vpto_extf_f4x2_to_bf16x2_ls4.pto` in this worktree.

Run from this worktree with:

```bash
TOOL=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt
CASE=test/lit/vmi_new/vmi_to_vpto_extf_f4x2_to_bf16x2_ls4.pto

"$TOOL" - -vmi-to-vpto=vmi-parts-trial=true -verify-each <<'IR'
module {
  func.func @fp4_widen(
      %src: !pto.vmi.vreg<64x!pto.f4E1M2x2,
                           #pto.vmi.layout<contiguous, lane_stride = 4>>)
      -> !pto.vmi.vreg<64x!pto.bf16x2, #pto.vmi.layout<contiguous>> {
    %r = pto.vmi.vcvt %src
        : !pto.vmi.vreg<64x!pto.f4E1M2x2,
                        #pto.vmi.layout<contiguous, lane_stride = 4>>
       -> !pto.vmi.vreg<64x!pto.bf16x2, #pto.vmi.layout<contiguous>>
    return %r : !pto.vmi.vreg<64x!pto.bf16x2, #pto.vmi.layout<contiguous>>
  }
}
IR

sed 's/pto.vmi.vstore/pto.vmi.store/' "$CASE" | \
  "$TOOL" - -vmi-to-vpto=vmi-parts-trial=true -verify-each
"$TOOL" "$CASE" -vmi-to-vpto=vmi-parts-trial=true -verify-each
"$TOOL" "$CASE" -vmi-to-vpto=vmi-parts-trial=true -verify-each \
  -mlir-print-ir-after-all -mlir-disable-threading
"$TOOL" "$CASE" -vmi-lower-unified-to-legacy \
  -vmi-mask-granularity-assignment -vmi-layout-assignment \
  -vmi-to-vpto
```

| Input/path | Exit | Observed result |
| --- | ---: | --- |
| Pure unified `vcvt` with return, trial | 0 | `pset_b8`, `vcvt {part = "P0"}` to `!pto.vreg<128xbf16>`, `vbitcast` to `!pto.vreg<64x!pto.bf16x2>`, return |
| Unified `vcvt` plus legacy `store`, trial | 0 | Same conversion, then `addptr`, `init_align`, `vstus`, `vstas` |
| Unified `vcvt` plus unified `vstore`, trial | 1 | Conversion graph is produced, but `pto.vmi.pack` and `pto.vmi.vstore` remain |
| Original legacy pass sequence (the lit RUN pipeline) | 1 | `pto.vmi.extf` remains after `vcvt` is rewritten |

The legacy pass rewrites this `vcvt` to `pto.vmi.extf` and `vstore` to
`pto.vmi.store`. The FP4 PDLL trial matches the unified `vcvt` root, so it
cannot repair the residual `extf` in that pipeline. This is the first blocker:
the pipeline must preserve this FP4 `vcvt` for the trial, or add support for
the corresponding legacy `extf` form.

The direct trial pipeline avoids that rewrite but has no conversion pattern
for unified `pto.vmi.vstore`. Its type converter inserts `pto.vmi.pack` to
feed the unconverted consumer (`VMIToVPTOConversionInternals.cpp`,
`materializeVPTOToVMI`). The IR-print command above shows the physical `pto.vcvt` and
`pto.vbitcast`, followed by `pto.vmi.pack` and `pto.vmi.vstore`. This is the
second blocker: lower `vstore` to legacy `store` before direct conversion, or
implement direct `vstore` lowering. Changing only the FP4 conversion graph or
the Pack rule does not complete this case.
