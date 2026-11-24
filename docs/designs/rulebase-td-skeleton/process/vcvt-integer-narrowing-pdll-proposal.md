<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Integer narrowing `vcvt`: proposed TD/PDLL trial

## Evidence and boundary

The proposed roots are exactly the 473 direct/legacy common successes in
[`vcvt-integer-narrowing-exact-matrix.md`](vcvt-integer-narrowing-exact-matrix.md).
That audit used a frozen `pto-test-opt` binary with SHA256
`745a57d4772cc6b0e511a41e8e65ab2da79c01be83cb57ebbe264fbd99f73ae5`.
Its local JSONL artifact is `PTOAS-5/.work/artifacts/vcvt-integer-narrowing.jsonl`
in the outer workspace. All 473 captured direct and legacy physical
graphs agree. This is evidence for fixed IR lowering graphs, not numerical
execution or automatic layout assignment.

`S32={si32,ui32,i32}` and `S16={si16,ui16,i16}`; `iN` is signless.
Every row below requires the `saturate` attribute to be present with the
listed value and requires `rounding` and `pmode` to be absent. `N` is the
logical element count. `c`, `ls2`, `ls4`, `d2`, and `d4` mean contiguous,
contiguous with lane stride 2/4, and deinterleaved by 2/4, respectively.

| Exact source and result set | Saturate | Layout and N | Roots |
| --- | --- | --- | ---: |
| `S32 -> S16` (all 9 pairs) | SAT, NOSAT | `c->ls2`: 1/2/4/8/64/128/256; `d2->c`: 2/4/8/64/128/256 | 234 |
| `S16 -> ui8` (3 pairs) | SAT, NOSAT | `c->ls2`: 1/2/4/8/64/128/256; `d2->c`: 2/4/8/64/128/256 | 78 |
| `S16 -> {si8,i8}` (6 pairs) | NOSAT | `c->ls2`: 1/2/4/8/64/128/256 | 42 |
| `S32 -> ui8` (3 pairs) | SAT, NOSAT | `c->ls4`: 1/2/4/8/64/128/256; `d4->c`: 4/8/64/128/256 | 72 |
| `S32 -> {si8,i8}` (6 pairs) | NOSAT | `c->ls4`: 1/2/4/8/64/128/256 | 42 |
| `si32 -> si8` (1 pair) | NOSAT | `d4->c`: 4/8/64/128/256 | 5 |
| **Total** | | | **473** |

The last row is additional to the `S32 -> {si8,i8}` stride row. Generate
unique record names from source, destination, saturation, relation, and N.
The TD expansion must produce exactly this set, with no wildcard records for
other types, counts, layouts, or optional attributes.

## Reusable physical graphs

Use fixed-arity rewrites built from the existing `PhysicalPartType`,
`FixedResults`, `pto.vmi.parts{1,2,4}`, and `pto.vmi.pack` interfaces in
`VMIParts4Trial.pdll`. Select the rewrite statically from each TD row.
The names below describe proposed graph families, not existing definitions.

| Family | Applicable roots | Input/output parts | Physical sequence |
| --- | --- | --- | --- |
| `NarrowBitcast{1,2,4}` | NOSAT `c->ls2/ls4` | `k/k` | Bitcast each source part directly to its corresponding destination part; no mask or physical `vcvt` |
| `NarrowSatStride{1,2,4}` | SAT `c->ls2/ls4` | `k/k` | One `PAT_ALL` source mask, then one `vcvt` per part with `sat=SAT` and `part=EVEN` for 2x or `part=P0` for 4x |
| `NarrowD2MergeOne` | SAT/NOSAT `d2->c` except 32->16 at N256 | `2/1` | Source mask, result mask, `EVEN` from source part 0, `ODD` from part 1, then one `vor` |
| `NarrowD2MergeTwo` | SAT/NOSAT 32->16 `d2->c` at N256 | `4/2` | Source mask, result mask, `EVEN/ODD` from source parts `(0,2)` and merge; repeat from `(1,3)` and merge |
| `NarrowD4MergeOne` | SAT/NOSAT `S32->ui8 d4->c` | `4/1` | Source mask, result mask, `P0/P1/P2/P3` from parts 0/1/2/3, then three `vor` operations |
| `NarrowD4SignedAlias` | NOSAT `si32->si8 d4->c` | `4/1` | Bitcast four `si32` source parts to `ui32`; run four `ui32->ui8` `P0/P1/P2/P3` leaves and three `vor` operations; bitcast the merged `ui8` result to `si8` |

For `NarrowBitcast` and `NarrowSatStride`, `k` is 1 through N64, 2 at
N128, and 4 at N256 for 32->16 and 32->8. For 16->8, `k` is 1 through
N128 and 2 at N256. The 2x leaves use a `b32` source mask for 32->16 or
`b16` for 16->8; 4x leaves use `b32`. The `d2->c` merge mask is `b16`
for 32->16 or `b8` for 16->8. The `d4->c` merge mask is `b8`. The saved
graphs have one source-mask setup and one result-mask setup per dense graph,
including the two-output N256 case. The bitcast-only family has neither.

Every physical leaf in a dense graph carries the root's exact SAT or NOSAT
value, with no physical `rnd`. The SAT stride leaves carry `SAT`; NOSAT
stride roots are bitcasts and therefore have no physical saturation
attribute. Preserve the source-part order above and pack the results in
output-part order. The signed alias is a separate graph because a direct
`si32->si8` physical `vcvt` is not the captured lowering. Its unsigned
conversion is only valid for the audited NOSAT root.

The three bitcast arities and three SAT stride arities can each share a
rewrite across width relations. Pass the statically chosen `EVEN`/`P0`
part attribute and physical source mask to the SAT stride rewrite; derive
part types from the exact root types. The two `d2` arities can share a
leaf-and-merge helper. Keep `d4` and the signed alias separate. This gives
ten fixed graph entry points and avoids generating one PDLL body per TD
record. If PDLL cannot accept a part attribute as a rewrite argument,
split only the SAT stride entry points by `EVEN`/`P0`; the TD row set and
physical graph requirements stay the same.

## TD and generator changes for implementation

Add an integer-narrowing multiclass to `VMICvtTrialPatterns.td` with one
record for each explicit SAT/NOSAT root above. Its graph ID must encode the
selected family and arity; mask width and stride part can be record fields
or fixed generator arguments. Preserve exact source spelling, including
signless `iN`, rather than broadening `alternateSourceElement`.

Add a dedicated exact-integer-narrow attribute mode to
`gen_vcvt_trial_pdll.py`. The current `saturate=1, rounding="none"` path
binds any saturation value and applies `DefaultRoundR`, which admits a
rounding attribute and would pass an invented `rnd` to the floating narrow
rewrites. Instead, emit a root with the literal required `saturate="SAT"`
or `saturate="NOSAT"`; reject both optional `rounding` and `pmode`; and
pass only the declared physical operands and saturation attribute to the
selected integer rewrite. Validate the new mode's record fields before
generating PDLL, including mask widths and the signed alias restriction.
Do not change the existing floating-point roots or their rounding modes.

Register the generated layouts only under
`-vmi-to-vpto=vmi-parts-trial=true`. A later implementation should compare
the resulting 473 pattern names with the expected tuple names. The current
layout table has no attribute predicate column, so SAT and NOSAT rows have
the same type/layout signature by design; it cannot distinguish their
legality or cost. Check uniqueness only after projecting the full
`(type, layout, attributes)` key from the matched PDLL root, and keep this
table shadow-only until then. The matrix is an allowlist for this batch,
not a rule to extrapolate to other N values or relations.

## Focused verification for implementation

1. Enumerate all 473 roots from the six TD groups; assert the exact record
   name set and layout-table rows. Check the SAT/NOSAT distinction in the TD
   records and generated PDLL roots, since the current layout table omits it.
2. For each root, lower the same IR through direct VPTO, legacy plus VPTO,
   and the trial switch. Require all three complete VPTO texts to agree,
   exactly one trial trace, no residual VMI or `unrealized_conversion_cast`,
   and the graph's ordered physical parts, masks, bitcasts, `vcvt`
   attributes, and result arity.
3. Check excluded edges: `d2->c` at N1, `d4->c` at N1/2, the wrong width
   relation (`c->ls4` for 2x and `c->ls2` for 4x), SAT to `si8/i8`, and
   dense signed/signless 8-bit results other than the audited alias.
   `si32->si8 SAT` must still fail the unified verifier. For an otherwise
   valid root, absent saturation, `rounding`, and `pmode` must not trigger
   the trial pattern.
4. Feed one representative result into a live VMI store and require complete
   lowering to a physical store with the trial graph still selected.

Use the neighboring integer-widening trial's complete-output comparison
test as the test structure. A passing test would establish graph equality
for the audited IR cells; it would not establish runtime numerical results
or support for layouts assigned automatically.
