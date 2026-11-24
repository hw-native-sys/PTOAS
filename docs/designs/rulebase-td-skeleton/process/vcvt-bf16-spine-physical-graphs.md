<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# BF16 Same-Layout and Spine `vcvt` Physical Graphs

## Scope and result

This audit takes exactly the 84 BF16/F32 same-layout and 56 16/32-bit spine
four-stage successes from
[`vcvt-gs-spine-bf16-intersection.md`](vcvt-gs-spine-bf16-intersection.md).
It excludes group-slot cells, d4-to-contiguous cells, and all failed stages.
The inputs have pre-assigned layouts. On the frozen `pto-test-opt` binary
SHA256 `81b09a4bc5e180bc696df55c43069ce15b508a1dcdec207a149fcc91433e9c39`,
all 140 direct and legacy VPTO texts are byte-identical, including ordered
physical operations and SSA wiring. The probe captures both graphs with
`-verify-each` and records normalized operand/result ports, physical chunk
types, attributes, and return order in its JSONL output.

| Cell set | Attribute form | Cells | Physical graph |
| --- | --- | ---: | --- |
| `bf16->f32`, same layout | none | 27 | Zero BF16, `pset_b16`, `vdup`, `vintlv`, `vbitcast`; no `vcvt` |
| `f32->bf16`, same layout `c` only | `SAT`, rounding absent | 3 | `pset_b32`, `vcvt(EVEN,R,SAT)`; merge at N128/256 |
| `f32->bf16`, same layout | `Z,SAT` | 27 | `pset_b32`, `vcvt(EVEN,Z,SAT)`; 17 cells merge |
| `f32->bf16`, same layout | `Z,NOSAT` | 27 | `vdintlv` and `vbitcast`; no `vcvt`; 10 cells use zero fill |
| `f32->f16/bf16`, spine d2/d4 | `SAT`, rounding absent | 28 | `pset_b32`, one `vcvt(EVEN,R,SAT)` per chunk |
| `f16/bf16->f32`, spine d2/d4 | none | 28 | `pset_b16`, one `vcvt(EVEN)` per chunk |

The 140 cells emit 314 physical `vcvt` leaves: 83 with `EVEN,R,SAT`,
155 with `EVEN,Z,SAT`, and 76 with `EVEN` alone. They emit 65 `pset_b16`
and 58 `pset_b32` masks, all `PAT_ALL`; 17 unmasked `Z,NOSAT` cells need
no mask. Non-`vcvt` operations total 37 scalar zero constants, 37 `vdup`,
93 `vintlv`, 158 `vdintlv`, and 598 `vbitcast`. There is no `vor`.
Fifty-four same-layout cells have no physical `vcvt`: all 27 BF16 widening
and all 27 `Z,NOSAT` narrowing cells.

## Ordered wiring

For a spine cell with K physical source/result chunks, the graph is one
mask followed by K `vcvt(arg_i,mask)` in argument order; result i is leaf i.
K is 1/2/2/2/2/2/4 for N=1/2/4/8/64/128/256 on d2, and
1/2/4/4/4/4/4 on d4. Each of the four type directions has 14 cells,
38 leaves, one mask per cell, and no interleave, bitcast, or merge. The
narrowing legs use `R,SAT`; widening legs have neither physical `rnd` nor
`sat`. A d2 or d4 spine relation is selected only inside the closed chain
described in the intersection audit; isolated success does not make it an
allocator candidate.

For same-layout `bf16->f32`, one BF16 zero, one b16 mask, and one `vdup`
are shared across all chunks. Each input `arg_i` feeds
`vintlv(zero,arg_i)` in argument order. When S=R, only interleave result
`#0` is bitcast to f32; when R=2S, both `#0` and `#1` are bitcast in that
order. The R bitcasts are returned in source-major order. Thus the counts
are exactly S `vintlv` and R `vbitcast`, with no physical rounding or
saturation attribute.

For same-layout `f32->bf16` with `SAT`, one b32 mask is shared. The S
physical leaves are ordered `vcvt(arg_i,mask)` with `part=EVEN`, `sat=SAT`,
and `rnd=R` for absent rounding or `rnd=Z` for explicit Z. When S=R, each
leaf returns directly. When S=2R, adjacent leaf pairs are bitcast to i16,
`vdintlv` combines each pair, result `#0` is bitcast back to BF16, and the
R results are returned in pair order. The merge counts are R `vdintlv`
and 3R bitcasts. Across the 30 SAT cells, 11 are direct and 19 merge.

For `Z,NOSAT`, every f32 input is bitcast to i16. When S=R, one shared
i16 zero vector is made with a scalar constant, b16 mask, and `vdup`;
each input view is `vdintlv(view_i,zero)`. When S=2R, adjacent input
views feed `vdintlv` without a mask or zero vector. Both forms select
interleave result `#1`, bitcast it to BF16, and return outputs in pair
order. There are R `vdintlv` and S+R bitcasts. Exactly 10 of the 27 cells
have S=R and require zero fill; the other 17 have S=2R. No physical
`rnd`, `sat`, or `vcvt` appears despite the source `rounding="Z"` attr.

## Same-layout shape matrix

`S/R` is BF16-widening source/result physical chunks; narrowing reverses
that ratio. `I/B` is widening `vintlv`/`vbitcast`. `V/D/B` is SAT
narrowing `vcvt`/`vdintlv`/`vbitcast`, for either explicit Z or the
rounding-absent contiguous cells. `D/B/Z0` is `Z,NOSAT` narrowing
`vdintlv`/`vbitcast`/zero-vector presence. Every row is one cell for each
of the three full-layout attribute forms; the extra rounding-absent SAT
form exists only at `c`.

| N | Layout | S/R | I/B | SAT V/D/B | NOSAT D/B/Z0 |
| ---: | --- | --- | --- | --- | --- |
| 64 | c | 1/1 | 1/1 | 1/0/0 | 1/2/1 |
| 64 | d2 | 2/2 | 2/2 | 2/0/0 | 2/4/1 |
| 64 | d4 | 4/4 | 4/4 | 4/0/0 | 4/8/1 |
| 64 | ls2 | 1/2 | 1/2 | 2/1/3 | 1/3/0 |
| 64 | ls4 | 2/4 | 2/4 | 4/2/6 | 2/6/0 |
| 64 | d2ls2 | 2/2 | 2/2 | 2/0/0 | 2/4/1 |
| 64 | d2ls4 | 2/4 | 2/4 | 4/2/6 | 2/6/0 |
| 64 | d4ls2 | 4/4 | 4/4 | 4/0/0 | 4/8/1 |
| 64 | d4ls4 | 4/4 | 4/4 | 4/0/0 | 4/8/1 |
| 128 | c | 1/2 | 1/2 | 2/1/3 | 1/3/0 |
| 128 | d2 | 2/2 | 2/2 | 2/0/0 | 2/4/1 |
| 128 | d4 | 4/4 | 4/4 | 4/0/0 | 4/8/1 |
| 128 | ls2 | 2/4 | 2/4 | 4/2/6 | 2/6/0 |
| 128 | ls4 | 4/8 | 4/8 | 8/4/12 | 4/12/0 |
| 128 | d2ls2 | 2/4 | 2/4 | 4/2/6 | 2/6/0 |
| 128 | d2ls4 | 4/8 | 4/8 | 8/4/12 | 4/12/0 |
| 128 | d4ls2 | 4/4 | 4/4 | 4/0/0 | 4/8/1 |
| 128 | d4ls4 | 4/8 | 4/8 | 8/4/12 | 4/12/0 |
| 256 | c | 2/4 | 2/4 | 4/2/6 | 2/6/0 |
| 256 | d2 | 2/4 | 2/4 | 4/2/6 | 2/6/0 |
| 256 | d4 | 4/4 | 4/4 | 4/0/0 | 4/8/1 |
| 256 | ls2 | 4/8 | 4/8 | 8/4/12 | 4/12/0 |
| 256 | ls4 | 8/16 | 8/16 | 16/8/24 | 8/24/0 |
| 256 | d2ls2 | 4/8 | 4/8 | 8/4/12 | 4/12/0 |
| 256 | d2ls4 | 8/16 | 8/16 | 16/8/24 | 8/24/0 |
| 256 | d4ls2 | 4/8 | 4/8 | 8/4/12 | 4/12/0 |
| 256 | d4ls4 | 8/16 | 8/16 | 16/8/24 | 8/24/0 |

`c`, `dK`, and `lsK` mean contiguous, deinterleaved K, and lane stride K;
`dKlsM` combines the latter two. The table's 27 rows cover each
`bf16->f32`, `Z,SAT`, and `Z,NOSAT` form. The three `c` cells also admit
rounding-absent `SAT`, with the same counts but physical `rnd=R`.

## Next PDLL batch

The exact candidate set is 140 roots: 84 same-layout rows and 56 spine
rows, with the attributes and layout/count bounds above. The capture has
96 distinct `(pair, attributes, layout, ordered SSA)` row groups after
collapsing identical N shapes, 29 exact ordered SSA forms when row names
and element types are ignored, and 21 structural forms when mask size,
rounding, saturation, and zero literal are also parameters. The four
implementation families are straight masked spine conversion (56 cells),
BF16 zero/interleave/bitcast widening (27), SAT conversion with optional
merge (30), and NOSAT deinterleave/bitcast with optional zero fill (27).
The three straight one/two/four-chunk structures overlap with the direct
SAT narrowing structures. These shape counts describe graph reuse; they
do not imply that one PDLL rewrite can express every arity.

Attribute absence and explicit `Z` must be distinct roots. In particular,
the SAT and NOSAT BF16 narrowing graphs cannot share a physical `vcvt`
rewrite. The probe did not test extra `pmode` or other attribute forms,
layout assignment outside the cited closed chain, execution semantics,
or numerical equivalence.

## Reproduce

From the authority worktree, with the binary frozen during the scan:

```sh
python3 docs/designs/rulebase-td-skeleton/process/probe-vcvt-bf16-spine-graphs.py \
  ../../../build-recon/tools/pto-test-opt/pto-test-opt \
  ../../../artifacts/vcvt-bf16-spine-graphs
```

The output directory receives `vcvt-bf16-spine-graphs.jsonl` with every
cell's direct and legacy graph, plus `vcvt-bf16-spine-summary.json` with
grouped counts and ordered operation names. The command reports
`cells=140`, `same_layout=84`, `spine=56`, `equal_text=140`,
`equal_graphs=140`, `exact_ordered_ssa_shapes=29`, and
`normalized_structure_shapes=21`.
