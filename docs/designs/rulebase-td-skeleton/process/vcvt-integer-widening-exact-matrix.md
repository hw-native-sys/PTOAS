<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Integer-source `vcvt` Widening: Exact Dense Matrix

## Authority, scope, and reproduction

Measured on 2026-10-13 in
`.work/upstream-port/workspaces/port-upgrade-recon` at `6057dfe74`, using the
main checkout binary
`/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt`.
The binary was not rebuilt for this audit. These results establish parse,
verifier, and VPTO lowering behavior, not numerical equivalence or NPU/CA-model
execution. All VMI inputs have pre-assigned dense layouts and omit rounding,
saturation, and pmode attributes. The two `si16`-to-float pairs also pass a
separate one-register physical `pto.vcvt` contract probe: `si16->f16` uses
`rnd="R"` without `part`; `si16->f32` uses `part="EVEN"` without `rnd`.

The nine source/result pairs are exactly the physically supported,
VMI-representable subset of the requested family:
`ui8->ui16/ui32`, `si8->si16/si32`, `ui16->ui32`,
`si16->ui32/si32/f16/f32`. Cross-signedness 8-bit-source pairs and
`ui16->si32` are excluded because the physical contract lacks those rows.
All nine selected physical rows passed one full 2048-bit-register verifier
probe with their required `part/rnd` and `b8/b16` mask. This verifies one
physical form per pair, not all part values or execution semantics.

The checked-in probe visits `N={1,2,4,8,64,128,256}`. `c` means
`#pto.vmi.layout<contiguous>`, `dK` means `deinterleaved=K`, and `lsK`
means contiguous with `lane_stride=K`. For 2x widening, it tests
`c->c`, `c->d2`, `ls2->c`, `d2->d4`, `ls2->d2`, `d2->d2`,
`c->d4`, `ls4->c`, and `d2->c`; for 4x widening it tests
`c->c`, `c->d4`, `ls4->c`, `d2->d4`, `ls2->d2`, `c->d2`,
`ls2->c`, `d4->d4`, `ls4->d2`, and `d2->c`; for same-width
`si16->f16` it tests `c->c`, `d2->d2`, `d4->d4`, `c->d2`,
and `ls2->c`. Thus the matrix has 553 cells, including deliberate
nonmatching relations as negative controls. It does not enumerate every
possible VMI layout or attribute combination.

From the authority worktree, run:

```sh
python3 docs/designs/rulebase-td-skeleton/process/probe-vcvt-integer-widening.py \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/artifacts/vcvt-integer-widening
```

The output directory, outside the source worktree, receives
`vcvt-integer-widening.jsonl` (one row per VMI cell) and
`vcvt-integer-widening-physical.json` (nine physical contract probes).
Each cell records verifier, legacy-plus-layout-validator, direct VPTO, and
legacy VPTO outcomes and all error lines. Successful lowering records source
and result physical chunk types, ordered `pto.vcvt` leaves with part/mask/type,
and the physical op sequence. The command prints:

```json
{
  "both_graphs_equal": 108,
  "both_passed": 108,
  "cells": 553,
  "passes": {
    "direct": 126,
    "layout": 392,
    "legacy": 108,
    "verify": 553
  },
  "physical_contract_passed": 9,
  "type_pairs": 9
}
```

## Exact lowering matrix

Every one of the 553 cells passes the unified `pto.vmi.vcvt` verifier. This
fact alone grants no layout or VPTO lowering support. The layout column below
means success of **`-vmi-lower-unified-to-legacy
-pto-validate-vmi-layout-ir`**; it is not the outcome of layout assignment.
`D` and `L` are direct `-vmi-to-vpto` and
`-vmi-lower-unified-to-legacy -vmi-to-vpto` on the same pre-assigned input.

| Pair family | Cells | Layout stage | D | L | Successful N/layout relation |
| --- | ---: | ---: | ---: | ---: | --- |
| `ui8->ui16`, `si8->si16`, `ui16->ui32`, `si16->si32` (each) | 63 | 63 | 18 | 18 | `ls2->c`: all seven N; `c->d2`: N=2/4/8/64/128/256; `d2->d4`: N=4/8/64/128/256 |
| `ui8->ui32`, `si8->si32` (each) | 70 | 70 | 18 | 18 | `ls4->c`: all seven N; `ls2->d2`: N=2/4/8/64/128/256; `c->d4`: N=4/8/64/128/256 |
| `si16->ui32` | 63 | 0 | 18 | 0 | Direct has the same 2x N/layout relation above; legacy rejects its result signedness |
| `si16->f16` | 35 | 0 | 0 | 0 | None of five layouts at any sampled N |
| `si16->f32` | 63 | 0 | 0 | 0 | None of nine layouts at any sampled N |

The other sampled layouts fail both lowering paths for the six same-signedness
integer pairs. The 108 D/L common successes emit identical captured physical
graphs. There are no legacy-only successes; the 18 additional direct successes
are all `si16->ui32`. The layout-validation stage accepts all 392 cells for
the six same-signedness integer pairs, including many that later fail lowering.
For `si16->ui32`, direct can lower a pre-assigned layout even though the
legacy-plus-layout-validation stage rejects all 63 cells. Therefore these
direct successes do not establish allocator or full-pipeline support.

## Physical graph inventory

All successful integer conversions use `pset_b8` and `!pto.mask<b8>` for
8-bit sources, or `pset_b16` and `!pto.mask<b16>` for 16-bit sources. Every
physical `vcvt` leaf has a full 2048-bit source and result register and the
part shown below; no successful leaf has `rnd` or `sat`. For the six
same-signedness integer pairs, the listed `vcvt` leaves plus one `pset` are
the entire captured graph: no `vor`, pack, interleave, or bitcast appears.
`S->R` counts physical source and result chunks in the function signature.

| Width/layout | N | S->R | Ordered physical parts |
| --- | --- | --- | --- |
| 2x, `c->d2` | 2/4/8/64/128; also 8-bit source at 256 | 1->2 | `EVEN,ODD` |
| 2x, `c->d2` | 16-bit source at 256 | 2->4 | `EVEN,EVEN,ODD,ODD` |
| 2x, `ls2->c` | 8-bit source N=1/2/4/8/64/128; 16-bit source N=1/2/4/8/64 | 1->1 | `EVEN` |
| 2x, `ls2->c` | 8-bit source N=256; 16-bit source N=128 | 2->2 | `EVEN,EVEN` |
| 2x, `ls2->c` | 16-bit source N=256 | 4->4 | `EVEN` x4 |
| 2x, `d2->d4` | 4/8/64/128/256 | 2->4 | `EVEN,EVEN,ODD,ODD` |
| 4x, `c->d4` | 4/8/64/128/256 | 1->4 | `P0,P1,P2,P3` |
| 4x, `ls2->d2` | 2/4/8/64/128 | 1->2 | `P0,P2` |
| 4x, `ls2->d2` | 256 | 2->4 | `P0,P0,P2,P2` |
| 4x, `ls4->c` | 1/2/4/8/64 | 1->1 | `P0` |
| 4x, `ls4->c` | 128 | 2->2 | `P0,P0` |
| 4x, `ls4->c` | 256 | 4->4 | `P0` x4 |

`si16->ui32` uses these same 2x part, mask, and chunk-count relations on its
18 direct successes, but has two distinct leaf graphs. For `ls2->c`, each
physical `vcvt` directly produces `ui32`. For `c->d2` and `d2->d4`, each
`vcvt` produces `si32`, followed by a `pto.vbitcast` to `ui32`; thus these
are not interchangeable with a plain one-leaf-per-result `si16->ui32`
graph. The direct path emits 2 or 4 bitcasts respectively, matching result
chunk count.

## Failure boundary

- `c->d2` at N1 and `d2->d4` at N1/2 fail both lowering paths for 2x
  integer widening; `c->d4` at N1/2 and `ls2->d2` at N1 fail for 4x.
  Direct reports `failed to apply conversion patterns`; legacy either reports
  that or an `extsi/extui` cast-table/source-layout error. These are observed
  shape thresholds, not generic verifier restrictions.
- For `si16->ui32`, legacy conversion creates `pto.vmi.extsi`, whose verifier
  requires a signed result, so both legacy VPTO and the measured
  legacy-plus-layout-validation stage reject all 63 cells before graph
  emission. Direct succeeds on the 18 relations above, sometimes via signed
  `vcvt` plus bitcast.
- For `si16->f16/f32`, legacy conversion creates `pto.vmi.sitofp`, whose
  verifier accepts only `si32->f32` or `si8->f16`. Direct reports
  `failed to apply conversion patterns` for every tested relation. The
  physical VPTO rows independently pass their one-register verifier probes;
  that fact does not supply a unified VMI lowering graph.

Source anchors: `lib/PTO/IR/VPTO/vcvt/VPTOVcvtInternal.h:250-335`
(physical type/attribute contract), `lib/PTO/IR/VMI/VMICvt.cpp:344-580`
(unified verifier), `lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:319-380`
(legacy dispatch), and
`lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp:7578-7680`
(direct class routing). This matrix is an input to candidate-rule selection;
every eventual rule still needs complete VPTO output comparison and runtime
validation appropriate to its numerical semantics.
