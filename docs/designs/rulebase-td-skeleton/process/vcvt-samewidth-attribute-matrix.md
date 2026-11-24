<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Same-width vcvt attribute matrix

This audit uses the unified `pto.vmi.vcvt` root with pre-assigned contiguous
layouts and N=1/2/4/8/64/128/256. It checks complete direct and legacy VPTO
output, not numerical execution or allocator selection. The tested type pairs
are the same-width physical contracts in
`lib/PTO/IR/VPTO/vcvt/VPTOVcvtInternal.h:187-260,323-335` and the VMI
attribute contracts in `lib/PTO/IR/VMI/VMICvt.cpp:398-550`.

| Pair | Attributes | Cells | Physical graph |
| --- | --- | ---: | --- |
| `si32->f32` | no optional attrs | 7 | one `pset_b32`; 1/2/4 `vcvt` by N, `rnd=R` |
| `f32->si32`, `f16->si16` | `SAT/NOSAT` times omitted or `R/A/F/C/Z` | 84 each | one source-width mask; 1/2/4 or 1/2 `vcvt`, forwarding `rnd/sat` |
| `f16->bf16` | omitted or `R/A/H/Z`, no saturate | 35 | one `pset_b16`; 1/2 `vcvt`, forwarding `rnd` |
| `bf16->f16` | `SAT/NOSAT` times omitted or `R/A/H/Z` | 70 | one `pset_b16`; 1/2 `vcvt`, forwarding `rnd/sat` |

Run from the authority worktree with the designated build binary:

```sh
python3 docs/designs/rulebase-td-skeleton/process/probe-vcvt-samewidth-attributes.py \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/artifacts/vcvt-samewidth-attributes.jsonl
```

On 2026-10-13 the command exited 0: 280/280 direct and legacy outputs were
byte-identical, with group counts 7, 84, 84, 35, and 70 in table order.
The probe checked every physical `vcvt`'s `rnd/sat` against the root and
confirmed 49 omitted-rounding cells were byte-identical to their explicit
`R` counterparts. The JSONL retains complete-output SHA-256 and ordered
physical op/attribute lists per cell.

Current opt-in PDLL covers all 280 cells in this matrix. The `f32->si32`
and `f16->si16` explicit `A/F/C/Z` forms expand into 56 rows; `f16->bf16`
and `bf16->f16` add 63 rows for their default and explicit `R/A/H/Z`
forms. Focused tests compare complete direct, legacy, and trial VPTO for
all 280 cells, including physical rounding and saturation attributes.
The layout table carries only type/layout signatures, so attribute variants
must remain distinct in any allocator-facing projection. These pre-assigned
contiguous cases do not establish allocator selection or device numerics.
