<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Unified `pto.vmi.vcvt` Type and Attribute Inventory

## Authority and measurement boundary

Measured on 2026-10-13 in `.work/upstream-port/workspaces/port-upgrade-recon`
at `0939b7382` with the designated binary at
`/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt`.
The source worktree
also had in-progress trial-rule edits; the binary was not rebuilt. This is a
parse/verifier/lowering inventory for that binary, not numerical or NPU
validation. The VMI verifier enforces equal positive logical lane counts, and
VMI vregs accept only 8-, 16-, and 32-bit storage elements. Thus `i64`,
`si64`, `ui64`, `index`, and `f64` are outside this VMI matrix even though the
physical `pto.vcvt` contract contains selected signed-64 forms.

`process/probe-vcvt-type-attribute-inventory.py` enumerates all 625 ordered
pairs of the 25 types
below at `N=64`, first without assigned layouts and with each of absent,
`SAT`, and `NOSAT` saturation. For every verifier-accepted pair, it used the
first accepted saturation spelling and tested nine **pre-assigned** dense
layout pairs with `-vmi-to-vpto` and, separately,
`-vmi-lower-unified-to-legacy -vmi-to-vpto`. It also tests each accepted pair
with explicit `R/A/F/C/Z/H` and that first accepted saturation spelling.
The three generated JSONL files retain each cell's first diagnostic and
physical `pto.vcvt` count. Reproduce from the authority tree with the main
checkout's build binary and a local, untracked output directory:

```sh
python3 docs/designs/rulebase-td-skeleton/process/probe-vcvt-type-attribute-inventory.py \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/artifacts/vcvt-type-inventory
```

It prints this summary; the output directory receives `vcvt-type-pairs.jsonl`,
`vcvt-type-layouts.jsonl`, and `vcvt-type-rounding.jsonl`:

```json
{
  "both_cells": 82,
  "direct_cells": 107,
  "direct_type_pairs": 58,
  "layout_cells": 1665,
  "legacy_cells": 139,
  "legacy_type_pairs": 74,
  "ordered_pairs": 625,
  "rounding": {
    "R/A/F/C/Z": 10,
    "R/A/Z/H": 38,
    "none": 137
  },
  "saturation": {
    "NOSAT": 1,
    "SAT/NOSAT": 70,
    "absent": 114
  },
  "types": 25,
  "verifier_accepted_pairs": 185
}
```

The complete type list is `si8/ui8/i8`, `si16/ui16/i16`,
`si32/ui32/i32`, `f16/bf16/f32/tf32`, six builtin FP8 forms
(`f8E4M3`, `f8E4M3FN`, `f8E4M3FNUZ`, `f8E4M3B11FNUZ`, `f8E5M2`,
`f8E5M2FNUZ`), `!pto.hif8`, `!pto.f8E8M0`, `!pto.hif8x2`,
`!pto.f4E1M2x2`, `!pto.f4E2M1x2`, and `!pto.bf16x2`.

## Complete unified-verifier type table

The table records every accepted destination among those 25 types. `-` means
none. In the `SAT/NOSAT` column, **both** values pass unless marked
`NOSAT only`. A listed destination does not imply any layout is lowerable.
Abbreviations: `F8` = all six builtin FP8 forms above; `Q` =
`F8, !pto.hif8, !pto.f8E8M0, !pto.hif8x2, !pto.f4E1M2x2,
!pto.f4E2M1x2`; `q` = `F8, !pto.hif8, !pto.f8E8M0`;
`I8/I16/I32` = all three signed, unsigned, and signless forms at that width;
`F` = `f16, bf16, f32, tf32`. The aliases are literal destination sets,
not physical type equivalences.

| Source | Saturate absent | `SAT` and `NOSAT`, except noted |
| --- | --- | --- |
| `si8` | `I16, I32, F, Q` | - |
| `ui8` | `I16, I32` | - |
| `i8` | `I16, I32` | - |
| `si16` | `I32, F, Q` | `I8` |
| `ui16` | `I32` | `I8` |
| `i16` | `I32` | `I8` |
| `si32` | `F, Q` | `I16, ui8, i8`; `si8` **NOSAT only** |
| `ui32` | - | `I8, I16` |
| `i32` | - | `I8, I16` |
| `f16` | `si32, bf16, f32, tf32` | `I8, si16, q` |
| `bf16` | `f32, tf32` | `si32, f16, q` |
| `f32` | - | `si16, si32, f16, bf16, q` |
| `tf32` | - | `f16, bf16, q` |
| `f8E4M3` | `F` | - |
| `f8E4M3FN` | `F` | - |
| `f8E4M3FNUZ` | `F` | - |
| `f8E4M3B11FNUZ` | `F` | - |
| `f8E5M2` | `F` | - |
| `f8E5M2FNUZ` | `F` | - |
| `!pto.hif8` | `F` | - |
| `!pto.f8E8M0` | `F` | - |
| `!pto.hif8x2` | - | - |
| `!pto.f4E1M2x2` | `!pto.bf16x2` | - |
| `!pto.f4E2M1x2` | `!pto.bf16x2` | - |
| `!pto.bf16x2` | `!pto.f4E1M2x2, !pto.f4E2M1x2` | - |

Counts: 185/625 pairs pass with at least one saturation spelling; 114 require
absence, 70 accept both `SAT` and `NOSAT`, and only `si32 -> si8` accepts
`NOSAT` alone. Same-width integer-to-integer pairs are rejected. Integer to
float requires an explicitly signed source; signless and unsigned integer
sources do not qualify. Packed FP4 pairs above are the only accepted
`bf16x2` combinations. `!pto.hif8x2` has no accepted pair in this pool.

For explicit `rounding`, 137 accepted pairs reject every tested mode; ten
accept exactly `R/A/F/C/Z` (`f16 -> I8/si16/si32`, `bf16 -> si32`,
`f32 -> si16/si32`, and `!pto.bf16x2 ->` either packed FP4 type); 38 accept
exactly `R/A/Z/H` (all other accepted FP-to-FP narrowing, including
same-width `f16 <-> bf16`). Rounding is optional in each case; this is
unified-verifier acceptance, not a promise that each mode reaches valid VPTO.
The verifier accepts omitted `pmode` or `pmode = "zero"`; a spot check rejected
`"merge"`, `"ZERO"`, and the empty string. No rounding-by-layout-by-length,
pmode-by-layout, or SAT/NOSAT-by-physical-path cross product was measured.

## Lowering and physical-contract intersection

The nine N64 layout pairs are `c->c`, `c->d2`, `ls2->c`, `d2->c`,
`c->ls2`, `c->d4`, `ls4->c`, `d4->c`, and `c->ls4`, where `c` is
contiguous, `dK` is deinterleaved by K, and `lsK` is contiguous with lane
stride K. Among 185 verifier-accepted pairs times nine layouts (1,665 cells),
107 cells across 58 type pairs passed direct lowering and 139 cells across
74 type pairs passed legacy lowering. Their intersection was 82 cells; 25
were direct-only and 57 legacy-only. Each cell used only its first accepted
saturation spelling, so these counts cannot be extended to both `SAT` and
`NOSAT` or any explicit rounding. A successful pass validates emitted IR,
not numerical equivalence.

Examples expose the main boundaries:

| Logical pair | Verifier / physical and measured lowering boundary |
| --- | --- |
| `f16 <-> bf16` | Accepted at `N=64,c->c` by both paths; sampled `N=1,128,256` also passed both. `bf16->f16` requires `SAT/NOSAT`; `f16->bf16` forbids saturation. |
| builtin FP8 or `!pto.hif8 -> f32` | Physical `vcvt` has these rows. Legacy passed `N=64,c->d4` and `ls4->c`; direct failed in the nine-layout probe. The unified verifier also admits destinations `f16/bf16/tf32`, beyond those physical rows. |
| `f32/f16/bf16 ->` builtin FP8 | Physical rows exist. Legacy passed selected `d4->c/c->ls4` or `d2->c/c->ls2` layouts; direct classifies only `f32/f16/bf16` as floating types and did not lower any FP8 destination. |
| `f32/f16 -> !pto.hif8` | Physical rows exist and legacy passed selected layouts. Physical rounding accepts only `A/H`, intersecting unified `R/A/Z/H`; `bf16->!pto.hif8` has no physical row and no measured lowering. |
| `si8/si16/si32 -> F8` or packed carriers | The broad unified signed-integer-to-float rule admits these pairs, but neither lowering path passed any of the nine N64 layouts. |
| `tf32` or `!pto.f8E8M0` involvement | Some pairs pass unified verification; neither lowering path passed a tested N64 layout. Neither type is classified by the physical `vcvt` contract. |
| packed FP4 `<-> !pto.bf16x2` | The four pairs pass unified verification, but neither path passed a tested N64 layout. The physical contract names FP4 and BF16 rather than the logical `bf16x2` carrier, so the bridge is material. |

For builtin FP8 narrowing, the physical rounding intersection is `R/A/H/Z`
from `f32` and `R/A/Z` from `f16/bf16`; physical `f16/bf16 -> FP8`
permits `F/C` but the unified verifier rejects them. For HiF8 narrowing,
the physical intersection is `A/H` from `f32/f16`; there is no `bf16` row.
These are source-code contract intersections, with legacy spot checks in
`vcvt-fp8-narrow-audit.md`; they are not a complete attribute/layout matrix.
Physical `part`, `rnd`, and `sat` requirements vary by type pair and width,
and direct/legacy lowering may use casts or rearrangement instead of a
one-to-one `pto.vcvt`.

## Length probes and current discrepancy

Selected `N=1,64,128,256` probes retained the same attributes and layouts:
`f16 <-> bf16 c->c` passed both paths at all four lengths;
`f16->f8E4M3FN c->ls2` and `f32->f8E4M3FN c->ls4` passed legacy at all
four but failed direct throughout; `f8E4M3FN->f32 c->d4` and
`si8->f16 c->d2` failed both paths at N1 but passed legacy or both,
respectively, at N64/128/256. `si32->si8 NOSAT c->ls4` passed both at all
four. Neither packed FP4 example (`bf16x2->f4E1M2x2 d4->c`,
`f4E1M2x2->bf16x2 c->d4`) passed either path at those lengths.
These samples prohibit treating N64 as an all-N result.

The existing
`test/lit/vmi_new/vmi_to_vpto_truncf_bf16x2_d4_packed4.pto` also failed
with `VMI-RESIDUAL-OP` under its complete RUN pass sequence using the
designated binary; its legacy `pto.vmi.truncf` remained. This is an observed
build/source discrepancy, not evidence that the FP4 graph is universally
impossible. Do not derive a new FP4 pattern from verifier acceptance alone.

Source anchors: `lib/PTO/IR/VMI/VMICvt.cpp:344-580` (classification and
attributes), `lib/PTO/IR/VMI/VMIHelpers.cpp:20-145,425-440` (FP contracts
and vreg width), `lib/PTO/IR/VMIInternal.h:69-118,284-291` (type helpers
and pmode), `lib/PTO/IR/VPTO/vcvt/VPTOVcvtInternal.h:70-470` (physical
classification and contract), `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp:7578-7680`
(direct class routing), and
`lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:171-380`
(legacy dispatch). The adjacent scalar, FP8, and group-slot audits give
deeper layout and attribute probes; no group-slot layout is in this matrix.
