<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# FP8 narrowing: remaining old-path graphs

This read-only audit sampled f32 `d4->c`, f32 `c->c` at N256, and
f16/bf16 `c->c` at N128/256. `c` means contiguous and `d4` means
deinterleaved 4. Results are f8E4M3FN, f8E5M2, and HiF8 where the
physical type pair exists. The probe uses every legal rounding mode,
including omission, and both `SAT` and `NOSAT`. It runs the registered
old pipeline through complete VPTO with `-verify-each`; this is a
compiler graph audit, not a numerical runtime check or an opt-in PDLL trial.

## Reproduce

From the authority worktree:

```sh
python3 docs/designs/rulebase-td-skeleton/process/probe-vcvt-fp8-narrow-next-graphs.py \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/fp8-narrow-next-scan \
  --workers 8
```

The probe invokes `-vmi-lower-unified-to-legacy
-vmi-mask-granularity-assignment -vmi-layout-assignment -vmi-to-vpto
-verify-each`. On 2026-10-13 it completed all 232 legal cells with binary
SHA-256 `81b09a4bc5e180bc696df55c43069ce15b508a1dcdec207a149fcc91433e9c39`;
the same SHA was observed after the run. The output is
`vcvt-fp8-narrow-next-graphs.jsonl` (232 records, 634158 bytes) and
`vcvt-fp8-narrow-next-summary.json` under the output directory. Each
record retains the complete old-path VPTO, its SHA-256, and ordered SSA
operations with exact operand/result ports, attributes, and physical types.
The first-pass SSA parser conflated named `vdintlv` results; the final
artifacts were rebuilt offline from the saved complete VPTO texts with
`--reparse`, preserving the original 232 compiler outputs.

| Source/layout | N | Cells | Static SSA family |
| --- | --- | ---: | --- |
| f32 `d4->c` | 4/8/64/128/256 | 130 | four P conversions and three merges |
| f32 `c->c` | 256 | 26 | four interleaves, then the same P/merge tail |
| f16/bf16 `c->c` | 128 | 38 | duplicate source chunk into one interleave, then EVEN/ODD merge |
| f16/bf16 `c->c` | 256 | 38 | two source chunks into one interleave, then EVEN/ODD merge |

For each f32 source/N, f8E4M3FN and f8E5M2 use omitted/R/A/H/Z,
and HiF8 uses omitted/A/H. For each f16 source/N, the two FP8 results
use omitted/R/A/Z and HiF8 uses omitted/A/H. Each bf16 source/N has
only the two FP8 results with omitted/R/A/Z; bf16->HiF8 has no
physical `pto.vcvt` pair. All 56 omitted-rounding cells are byte-identical
to the corresponding explicit default (R for FP8, A for HiF8) at the
same source, layout, N, destination, and saturation. All modes and
saturations retain the four SSA structures below; only `rnd`, `sat`, and
physical element types vary.

## Ordered SSA

The following notation names the physical function arguments `a0..a3`,
one input mask `m32` or `m16`, one b8 merge mask `m8`, and `vK` for the
conversion with part K. Every mask is `PAT_ALL`. The displayed order is
the actual old-path operation order, including mask creation.

1. f32 `d4->c`, all five N: `m32`, `m8`, then
   `vP0=vcvt(a0,m32)`, `vP1=vcvt(a1,m32)`,
   `vP2=vcvt(a2,m32)`, `vP3=vcvt(a3,m32)`;
   `t0=vor(vP0,vP1,m8)`, `t1=vor(t0,vP2,m8)`,
   `result=vor(t1,vP3,m8)`. All five N have this exact ordered port graph.
2. f32 `c->c`, N256: first `vdintlv(a0,a1)->(l0,h0)` and
   `vdintlv(a2,a3)->(l1,h1)`, then
   `vdintlv(l0,l1)->(ll,lh)` and `vdintlv(h0,h1)->(hl,hh)`.
   Create `m32`, `m8`; convert `ll/P0`, `hl/P1`, `lh/P2`, `hh/P3`
   in that order with `m32`, then merge P0/P1, add P2, add P3
   with the shared `m8` as in the d4 graph.
3. f16/bf16 `c->c`, N128: `vdintlv(a0,a0)->(l,h)`.
   N256 differs only in the operand pair: `vdintlv(a0,a1)->(l,h)`.
   Then create `m16`, `m8`; convert `l/EVEN` and `h/ODD`
   with `m16`; `result=vor(vEVEN,vODD,m8)`.

The f32 graphs share the ordered conversion/merge tail, but `c->c`
requires four preceding interleaves and different source binding.
The two 16-bit graphs share the conversion/merge tail with the current
`d2->c` topology; their interleave must be explicit, and N128 versus
N256 needs separate source operands. They are therefore four static
binding graphs, with type, rounding, and saturation as parameters.
The opt-in TD/PDLL trial now expands these four binding graphs into 116
patterns, covering all 232 audited saturation/rounding cells. A focused
lit check compared complete legacy and trial VPTO bytes for every cell;
all 232 matched, including the order of independent `vcvt` leaves before
the `vor` chain. The trial retains one input mask and one b8 merge mask per
graph, with the f32 `vor` operations reusing the latter. Six invalid
controls and two store consumers also passed. This does not establish
allocator selection or numerical device behavior.
