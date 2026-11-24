<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Integer Widening `vcvt` PDLL Trial

## Boundary

The trial adds exactly 108 roots from the direct/legacy common-success set in
[`vcvt-integer-widening-exact-matrix.md`](vcvt-integer-widening-exact-matrix.md).
The four 2x pairs are `ui8->ui16`, `si8->si16`, `ui16->ui32`, and
`si16->si32`; the two 4x pairs are `ui8->ui32` and `si8->si32`. Each pair
has 18 count/layout cells:

| Width | Relation | Counts |
| --- | --- | --- |
| 2x | `ls2->c` | 1, 2, 4, 8, 64, 128, 256 |
| 2x | `c->d2` | 2, 4, 8, 64, 128, 256 |
| 2x | `d2->d4` | 4, 8, 64, 128, 256 |
| 4x | `ls4->c` | 1, 2, 4, 8, 64, 128, 256 |
| 4x | `ls2->d2` | 2, 4, 8, 64, 128, 256 |
| 4x | `c->d4` | 4, 8, 64, 128, 256 |

The roots require exact source/result types and layouts and the absence of
`rounding`, `saturate`, and `pmode`. They do not claim support for
`si16->ui32`, `si16->f16/f32`, other layouts, smaller shape thresholds,
or attribute-bearing forms. `si16->ui32` has direct successes but no legacy
successes in the audit.

## Physical Graphs

Each graph emits one `PAT_ALL` mask at source granularity (`b8` or `b16`),
full-register `pto.vcvt` leaves, and a pack of the ordered result chunks.
The 2x dense relation uses `EVEN`, while its split relations use `EVEN`
followed by `ODD`. The 4x dense relation uses `P0`, `ls2->d2` uses `P0`
followed by `P2`, and `c->d4` uses `P0,P1,P2,P3`. Chunk repetition at
N128/256 follows the physical graph inventory in the audit. No graph
forwards optional conversion attributes or emits physical `rnd`/`sat`.

The roots are generated from `VMICvtTrialPatterns.td` and are selected only
with `-vmi-to-vpto=vmi-parts-trial=true`. Default lowering and layout
assignment are unchanged. The generated layout table grows from 604 to 712
entries.

## Reproduction

From the authority worktree, with its configured build directory:

```sh
ninja -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon \
  -j16 pto-test-opt PTO_VMIPartsTrialLayoutGen
python3 test/lit/vmi_new/Inputs/check_pdll_layout_table.py \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/lib/PTO/Transforms/VMIPartsTrialLayouts.json
python3 test/lit/vmi_new/Inputs/check_vcvt_integer_widen_trial.py \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/lib/PTO/Transforms/VMIPartsTrialLayouts.json
```

The focused test compares complete direct, legacy, and trial VPTO text for
all 108 cells. It also checks physical parts, mask count, absence of
physical rounding/saturation, excluded type/shape roots, optional attribute
roots, and a live store consumer. This is compiler graph equivalence for
the sampled cells, not numerical execution or NPU validation.
