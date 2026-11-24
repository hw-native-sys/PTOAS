<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# FP8/HiF8 to f32: remaining widening graph design

Status update: the seven graph shapes below were later implemented and
validated for all 133 sampled cells. See the
[integration record](vcvt-fp8-remaining-widen-trial.md); the text below
preserves the pre-implementation design evidence.

This is a read-only design mapping of the 133 legacy-only cells in the
[uncovered-layout audit](vcvt-fp8-uncovered-layout-audit.md). It uses that
audit's recorded physical-operation summaries and representative read-only
legacy probes to identify reusable physical graph shapes. No graph proposed here has been
implemented or shown to match through PDLL. The evidence is compiler IR, not
numerical or device execution. `c` means contiguous, `d2` deinterleaved 2,
and `ls2` contiguous with lane stride 2. All roots are attribute-free
`pto.vmi.vcvt` from an 8-bit format to `f32` with pre-assigned layouts.

The seven sources are `f8E4M3`, `f8E4M3FN`, `f8E4M3FNUZ`,
`f8E4M3B11FNUZ`, `f8E5M2`, `f8E5M2FNUZ`, and `!pto.hif8`. The
[sweep probe](probe-vcvt-fp8-uncovered.py) and the original audit's generated
`.work/fp8-uncovered-audit-stable.jsonl` records show the same operation
sequence for all seven sources at each relation/count. The sweep found
legacy success and no trial success for these 133 cells; the other 84
`c->d4` and `ls4->c` cells already have trial coverage.

## Physical shapes

The notation `U8`, `U16`, and `U32` means physical unsigned carrier
registers; `S` is an FP8/HiF8 physical source register. Each extracted
carrier is bitcast back to the original source element type before `vcvt`.
`z(a,b)` is two ordered `vzunpack` operations with selector `a` on U8 to
U16 and selector `b` on U16 to U32. Each conversion tail uses one
`pset_b8 PAT_ALL` mask and has no `rnd` or `sat` attribute; `ls2->c`
N256 has a separate b8 mask for its carrier merge.

| Proposed wrapper | Relation and N | Cells | Ordered source preparation and conversion parts | Complexity |
| --- | --- | ---: | --- | --- |
| `CCOne` | `c->c`, 1/2/4/8/64 | 35 | `S -> U8`, `z(0,0)`, `U32 -> S`; `P0` | Medium |
| `CCTwo` | `c->c`, 128 | 7 | Two independent source casts/extractions: `z(0,0)`, `z(0,1)`; `P0,P0` | Medium |
| `CCFour` | `c->c`, 256 | 7 | Four extractions from one source: `z(0,0)`, `z(0,1)`, `z(1,0)`, `z(1,1)`; `P0` four times | Medium/high |
| `CD2Two` | `c->d2`, 2/4/8/64/128 | 35 | `S -> U8`, one 8-to-16 `vzunpack` with selector 0, `U16 -> S`; `P0,P2` from that same prepared source | Medium |
| `LS2One` | `ls2->c`, 1/2/4/8/64 | 35 | `S -> U16`, `vpack LOWER`, `U8 -> S`; then `CCOne` preparation and `P0` | High |
| `LS2Two` | `ls2->c`, 128 | 7 | Same LOWER pack, then `CCTwo` selectors and `P0,P0` | High |
| `LS2Four` | `ls2->c`, 256 | 7 | Two source chunks cast to U16, `vpack LOWER,HIGHER`, b8 `vor`, `U8 -> S`; then `CCFour` selectors and four `P0` conversions | High |

For `c->c`, the legacy output creates the index constants before the
extraction chains, places the mask after all source preparation, and emits
all `vcvt` operations after that mask. At N128/256 the source bitcast and
unpack chain are repeated per result chunk. `c->d2` has only one prepared
source for both conversions. `ls2->c` N256 has two distinct b8 masks: one
before the `vor` carrier merge and one before the four conversions. These
orders and the physical type/SSA wiring matter for complete VPTO byte
equality, beyond matching the list of conversion parts.

## Reuse boundary

The existing [widening rewrites](../../../../lib/PTO/Transforms/VMIToVPTO/VMIParts4Trial.pdll)
`WidenFP8DenseOne/Two/Four` implement one/two/four masked `P0` conversions,
and `WidenIntP0P2Two` implements the `P0,P2` conversion order. They extract
the original VMI source parts inside their graph bodies, so none can be
selected unchanged for a source that first needs bitcasts, `vzunpack`,
`vpack`, or `vor`. Their conversion-and-pack tails are candidates for
shared helper rewrites. The [current widening TD](../../../../lib/PTO/Transforms/VMIToVPTO/VMICvtTrialPatterns.td)
already groups source spellings as E4A (two), E4B (two), E5 (two), and HiF8
(one); that grouping can be reused without one graph per source.

The seven proposed wrappers are graph *shapes*, not seven implemented
patterns. Each wrapper needs exact root layouts/counts and must keep the
legacy source preparation and conversion order. The relation/count domain
has `7 + 7 + 5 = 19` signatures. Four source-group TD records per
signature give **76 estimated TD rows**, representing `19 * 7 = 133`
actual source-type cells. This estimate assumes the existing alternate
source-spelling mechanism; it does not count generated PDLL expansions or
claim that any row currently matches.

`pto.vzunpack` and `pto.vpack` are not constructed by the existing widening
PDLL graphs, so their PDLL operand/type construction needs a focused compile
probe before broad registration. The eventual trial should compare complete
legacy/trial VPTO bytes for all 133 cells, including all seven source types,
and reject excluded counts, layouts, and optional attributes. In particular,
`c->d2` N1/256 did not complete legacy lowering in the source audit and
must remain outside these exact rows.
