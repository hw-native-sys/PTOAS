<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
-->

# Unified vcvt: group-slot, spine, and BF16 intersections

This is an IR-level audit of **pre-assigned** layouts in the authoritative
`.work/upstream-port/workspaces/port-upgrade-recon` tree, using the existing
`.work/build-recon/tools/pto-test-opt/pto-test-opt` binary. No rebuild was
performed against in-progress TD/PDLL edits. A cell counts as the strict
intersection only when the unified verifier, legacy layout-validation pass,
direct VPTO conversion, and legacy-to-VPTO conversion all exit 0. This does
not establish allocator selection, numerical behavior, or PDLL coverage.

## Group slots

The reproducible 224-cell probe and full results are in
`vcvt-group-slot-audit.md`. `!pto.vmi.vreg` requires `N=num_groups`, so
`G=1/2/4/8` admits only the corresponding `N=1/2/4/8`; all tested
`N=64/128/256` with those G fail the type verifier. Useful strict-intersection
tuples from that probe (attributes are omitted except where stated):

| Type pair | Source -> result layout | N=G |
| --- | --- | --- |
| `f16<->f32`, `bf16->f32`, `f32->bf16` with `SAT` | `gs(G,slots=1)` -> same | 1, 2, 4, 8 |
| `bf16<->f32` (`f32->bf16` with `SAT`) | `gs(G,slots=8)` -> same | 2, 4, 8 |
| `si32->f32`, `f32->si32` with `SAT`; `si8->si16/si32`, `ui8->ui16/ui32`, `si16->si32` | `gs(G,slots=8)` -> same | 1, 2, 4, 8 |
| `f16/bf16->f32`, `f32->f16/bf16` with `SAT` | widening `gs(G,slots=8,stride=2)` -> `gs(G,slots=8)`; narrowing reverse | 1, 2, 4, 8 |

The S8 `f16<->f32` same-layout cells are direct-only; S8
`bf16<->f32` at G=1 are also direct-only. Group-slot `bf16<->f16` has
no measured complete lowering. These boundaries must remain separate from
the rows above. S1 uses G physical input and output registers; S8 uses one
of each. The `bf16->f32` S8 graph uses interleave/bitcast rather than a
physical `pto.vcvt`.

## Spine composite legs

For each `N=1/2/4/8/64/128/256`, both `f32->f16` with `SAT` and
`f16->f32` pass all four stages for these pre-assigned relations:

| Narrowing | Widening | Physical `vcvt` count at N=1/2/4/8/64/128/256 |
| --- | --- | --- |
| `f32 d2 -> f16 d2ls2` | `f16 d2ls2 -> f32 d2` | 1/2/2/2/2/2/4 |
| `f32 d4 -> f16 d4ls2` | `f16 d4ls2 -> f32 d4` | 1/2/4/4/4/4/4 |

The same `f32<->bf16` composite legs also pass all four stages for those N
with `SAT` on narrowing. `f32<->f8E4M3FN` d2/d4 composite legs are
verifier- and layout-valid and legacy-lowerable, but **direct conversion
fails** (`1101` in stage order); they are outside the strict intersection.
All tested successful 16/32-bit composite graphs have no `pto.vor`.

These results establish support for an already attached layout. The scoped
table and planner only propose these rows inside a matched closed
`<up,down,up,down>` chain with a single-consumer narrow handoff. Its preferred
rows specialize N=128 to d2, while the existing 256-lane nested chain uses
d4. The full legacy assignment/lowering pipeline on
`test/lit/vmi_new/vmi_layout_assignment_cast_roundtrip.pto` exits 0; that
test supplies the chain-level evidence. Isolated N=1/2/4/8/64 passes do not
prove that a planner will select a composite relation for those N.

## BF16/F32 same-layout and d4-to-contiguous cases

Here `c`, `d2`, `d4`, `ls2`, `ls4`, `d2ls2`, `d2ls4`, `d4ls2`, and
`d4ls4` denote the corresponding identical source/result layouts. For
`N=64/128/256`, all four stages pass for `bf16->f32` on all nine sampled
layouts. They also pass for `f32->bf16` on all nine with explicit
`rounding="Z"`, whether `saturate="SAT"` or `"NOSAT"`. The
`Z/NOSAT` d4->d4 example emits four `pto.vdintlv` and eight bitcasts,
with no physical `pto.vcvt`; `Z/SAT` emits four `pto.vcvt` instead.
The two attribute forms therefore need different graph declarations.

With `f32->bf16, SAT` and omitted rounding, only `c->c` passes all four
stages at N=64/128/256. The other eight sampled same-layout cells pass the
verifier and both VPTO paths but fail the separate legacy layout-validation
pass (`1010`). Every sampled same-layout form at N=1/2/4/8 is verifier-only
(`1000`). For `f32 d4 -> bf16 c` with either `SAT` or `Z/NOSAT`, the strict
intersection is N=128/256; N=4/8/64 pass direct VPTO but fail layout
validation and legacy VPTO (`1010`), and N=1/2 are verifier-only. The
N=128/256 d4->c acceptance is explicitly for an already assigned d4
producer; it is not an ordinary solver candidate.

## Reproduce

From the authoritative worktree, the process-local probe regenerates every
reported cell and checks the documented BF16/spine boundaries, selected
group-slot boundaries, and each group's status distribution. Its status digits
mean unified verifier, legacy layout
validation, direct VPTO, and legacy VPTO, in that order. Run:

```bash
python3 docs/designs/rulebase-td-skeleton/process/probe-vcvt-gs-spine-bf16.py \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt
```

Observed stdout (exit 0):

```text
group_slots: total=224 intersection=146 1000:20 1010:10 1100:32 1110:16 1111:146
group_shape_reject: total=12 intersection=0 0000:12
spine_16_32: total=56 intersection=56 1111:56
spine_fp8: total=28 intersection=0 1101:28
bf16_same_layout: total=252 intersection=84 1000:144 1010:24 1111:84
bf16_d4_to_c: total=14 intersection=4 1000:4 1010:6 1111:4
closed_spine_chain: exit=0
```

For the next TD batch, treat each row as an exact `(type pair, attributes,
N, source layout, result layout, physical graph)` tuple. Start with the
strict-intersection rows above; keep group-slot arity, spine chain scope,
BF16 zero-rounding graph, and validation-only d4->c admission explicit.
