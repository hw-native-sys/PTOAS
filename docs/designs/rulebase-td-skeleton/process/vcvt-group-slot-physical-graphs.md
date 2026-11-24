<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Group-Slot `vcvt` Physical Graphs

## Scope

This audit captures complete direct and legacy VPTO output for the 146
four-stage successes in
[`vcvt-gs-spine-bf16-intersection.md`](vcvt-gs-spine-bf16-intersection.md).
The same probe rechecks the other 78 pre-assigned, verifier-valid group-slot
cells and 12 deliberately invalid `N != G` controls. The 146 outputs are
byte-identical between the two lowering paths, including physical function
signatures, ordered operations, SSA ports, and return order. This is an
IR-level observation; it does not establish execution or allocator choice.

The exact input has `N=G` with G=1/2/4/8. `S1` means the identical
source/result `gs(G,slots=1)` layout; `S8` means identical
`gs(G,slots=8)` with unit lane stride. `Natural` is the width-matched
slots=8 relation: source stride 2/4 for widening, result stride 2/4 for
narrowing. The measured intersections are S1=60, S8=34, and Natural=52.

| Family | Exact supported pairs | G | Graph per cell |
| --- | --- | --- | --- |
| S1 | `f16->f32`, `f32->f16/bf16`, `si32->f32/si16`, `f32->si32`, `f16->si8/ui8`, `ui32->ui8`, `si8->si16/si32`, `ui8->ui16/ui32`, `si16->si32` | 1,2,4,8 | G source/result registers and G `vcvt` leaves; one shared mask |
| S1 | `bf16->f32` | 1 | One b16 mask and one `vcvt(EVEN)` |
| S1 | `bf16->f32` | 2,4,8 | Shared BF16 zero and b16 mask; G `vintlv` plus G `vbitcast`, no `vcvt` |
| S8 | `bf16->f32`, `f32->bf16` | 2,4,8 | BF16 zero/interleave/bitcast widening; one masked `vcvt` narrowing |
| S8 | `si32->f32`, `f32->si32`, `si8->si16` | 1,2,4,8 | One mask and one `vcvt` |
| S8 | `ui8->ui16`, `si16->si32` | 1,2,4,8 | One index-zero constant and one `vzunpack` or `vsunpack` |
| S8 | `ui8->ui32`, `si8->si32` | 1,2,4,8 | One index-zero constant and two chained `vzunpack` or `vsunpack` |
| Natural | `bf16/f16->f32`, `f32->bf16/f16`, `f16->si8/ui8`, `si32->si16`, `ui32->ui8`, `si8->si16/si32`, `ui8->ui16/ui32`, `si16->si32` | 1,2,4,8 | One source/result register, one mask, one `vcvt` |

The table covers 15 type/attribute pairs and exactly 146 cells.
Narrowing inputs use `saturate="SAT"`; widening and `si32->f32`
omit saturation. `f32->si32` also has `SAT`. No explicit rounding or
`pmode` was sampled. The separate source attribute and physical leaf
attribute are important: omitted rounding on floating-to-integer and
floating narrowing forms emits `rnd="R"`; integer narrowing
`si32->si16` and `ui32->ui8` has no physical `rnd`.

## SSA and Attributes

In the straight `vcvt` family, one b8/b16/b32 mask is shared across
the cell. S1 uses `vcvt(arg_i,mask)` in i=0..G-1 order and returns each
leaf in the same order. S8 and Natural use one `vcvt(arg0,mask)` and
return it. The part is `EVEN` for all 2x conversions, `P0` for 4x,
and absent for the same-width `si32->f32` and `f32->si32` pair.
Mask literals are graph data, not a universal `PAT_ALL`: the 130 masked
cells use `PAT_ALL` 51 times, `PAT_VL1` 36, `PAT_VL8` 23,
`PAT_VL16` 12, and `PAT_VL32` 8. The structured JSONL records each
literal against its exact type/layout/G cell.
The physical leaf attribute sets observed in the entire intersection are:

| Leaf attributes | Count | Pairs |
| --- | ---: | --- |
| `part=EVEN, rnd=R, sat=SAT` | 79 | `f32->f16/bf16`, `f16->si8/ui8` |
| `part=EVEN, sat=SAT` | 19 | `si32->si16` |
| `part=EVEN` | 85 | 2x widening, including BF16 G1 S1 |
| `part=P0, sat=SAT` | 19 | `ui32->ui8` |
| `part=P0` | 38 | 4x integer widening |
| `rnd=R, sat=SAT` | 19 | `f32->si32` |
| `rnd=R` | 19 | `si32->f32` |

S1 `bf16->f32` at G=2/4/8 makes one BF16 scalar zero, one b16 mask,
and one `vdup`; each `arg_i` feeds `vintlv(zero,arg_i)`. It bitcasts
the interleave's `#0` result to f32 and returns the G bitcasts in input
order. S8 `bf16->f32` at G=2/4/8 is the same graph with only `arg0`,
one interleave, and one bitcast. G1 S1 and every Natural BF16 widening
cell instead use the straight masked `vcvt(EVEN)` graph. Thus a BF16
root cannot be selected by pair alone.

S8 integer unpack cells contain no mask and no `vcvt`. `ui8->ui16`
uses `vzunpack(arg0,index_zero)`, while `si16->si32` uses
`vsunpack(arg0,index_zero)`. The 4x forms `ui8->ui32` and
`si8->si32` feed the first unpack result into a second unpack with
the same index-zero constant. All four return the final unpack result.
The corresponding Natural cells use `vcvt` with `EVEN` or `P0`, so
the S8 unit-stride and Natural rows need distinct physical graphs.

Across all 146 cells the physical inventory is 278 `vcvt`, 43 b16
masks, 51 b32 masks, 36 b8 masks, 22 scalar constants, 6 `vdup`,
17 `vintlv`, 17 `vbitcast`, 12 `vsunpack`, and 12 `vzunpack`.
Twenty-two cells have no `vcvt`: six BF16 interleave cells and
16 integer unpack cells. The captured JSONL retains full source/result
physical chunk types and all SSA input and result ports.
Counting mask literal as part of the graph gives 55 distinct ordered SSA
forms after removing type/layout labels. Twenty structural forms remain
when mask granularity/pattern, rounding, saturation, and constant literals
are treated as parameters. These counts describe graph reuse, not a
promise that one PDLL rewrite can express each arity.

## Cost Roles and Boundaries

S1 fixes G physical carriers and costs G conversion leaves for ordinary
forms, or G interleaves and bitcasts for BF16 widening at G>1.
Natural fixes one carrier and one `vcvt` for its supported pairs.
S8 fixes one carrier but may cost a `vcvt`, one or two unpack stages,
or BF16 zero/interleave/bitcast. These are useful cost roles for a
future group-slot rule table: per-group conversion, packed natural
conversion, and packet reinterpretation. At G=8 the straight S1 graph
has eight `vcvt` leaves versus Natural's one; that is a graph count,
not a measured latency or allocator preference. A candidate must be
conditioned on exact type, source attributes, G, slots, and stride.

The 224 verifier-valid cells retain status distribution `1111:146`,
`1110:16`, `1010:10`, `1100:32`, and `1000:20`, in verifier,
legacy layout validation, direct VPTO, legacy VPTO order. The 26
direct-only cells are S8 unit-stride `f16<->f32` (8), S8 BF16/F32
at G1 (2), and S8 unit-stride `si32->si16`, `ui32->ui8`,
`f16->si8/ui8` (16). They are outside the 146-row candidate set.
The other 52 verifier-valid failures are `bf16<->f16` S1/S8 (16,
`1000`), `si8->f16` S1/S8/Natural (12, `1100`),
`si32->si8` S1/S8/Natural (12, `1100`), and
`f16->f8E4M3FN` S1/S8/Natural (4 `1000`, 8 `1100`).
The 12 `N != G` controls still fail at type verification (`0000`).
These facts apply to pre-assigned layouts. They do not demonstrate that
the allocator proposes or selects these rows.

## Reproduce

From the authority worktree, while the configured binary is frozen:

```sh
python3 docs/designs/rulebase-td-skeleton/process/probe-vcvt-group-slot-graphs.py \
  ../../../build-recon/tools/pto-test-opt/pto-test-opt \
  ../../../artifacts/vcvt-group-slot-graphs
```

The output directory receives full direct/legacy VPTO and ordered SSA
graphs for 146 cells in `vcvt-group-slot-graphs.jsonl`, all 236 stage
statuses in `vcvt-group-slot-status.jsonl`, and grouped per-G operation
costs in `vcvt-group-slot-summary.json`. The probe requires exactly
146 four-stage successes and the documented failure distribution. On the
frozen `pto-test-opt` SHA256
`9cf3d736165b18339359e4c397a63ecc1237cbb16f12e0241cfa6ad4b01277f7`,
all 146 captured direct/legacy VPTO texts and ordered SSA graphs match.
