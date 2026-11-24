<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Unified `vcvt` type-pair tightening audit

## Later signless-widening decision

The 101-pair boundary below is the historical executable-pair audit. A later
semantic decision rejects all nine integer widening pairs with signless
`i8/i16` sources: `i8` to each `si16/ui16/i16/si32/ui32/i32`, and `i16`
to each `si32/ui32/i32`. Their signed versus unsigned extension is
unspecified, and [the widening audit](vcvt-integer-widening-remaining-td-audit.md)
finds different direct/legacy physical views in seven N64 cells. The current
verifier therefore retains **92 of the historical 185 pairs** and rejects
**93**. The pair counts and graph observations below remain an account of
the earlier 101-pair executable boundary, not the current legal contract.

## Decision boundary

This audit starts from the 185 historically verifier-accepted ordered pairs in
[`vcvt-type-attribute-inventory.md`](vcvt-type-attribute-inventory.md). It
records the executable type-pair boundary; it does not claim that every count, layout, or
attribute form of a retained pair lowers. A successful cell below has a
pre-assigned layout and complete VPTO conversion through at least one
currently available path: direct, legacy, or the opt-in PDLL trial. The
evidence is compiler IR verification, not numerical or device execution.

The original N64 nine-layout inventory has 86 pairs with a complete direct
or legacy lowering. The later exact integer-narrowing audit supplies 11
more pairs whose NOSAT forms succeed while the first accepted SAT form in
that inventory failed. The packed FP4 trial supplies four more pairs through
its opt-in switch; two narrowing pairs also lower through the legacy path
on `ls2->d2`. This makes 99 registered-path pairs plus two trial-only
widening pairs, or 101 demonstrated pairs. The group-slot, spine, same-width, and
FP8 audits add cells and attribute forms, but no further pair to this union.
The remaining 84 split into 82 without a current physical conversion route
and two with a physical row but no complete VMI lowering route.

| Verifier-accepted category | Demonstrated pair count | No current physical route | Pending |
| --- | ---: | ---: | ---: |
| Integer to integer, all different-width signed/unsigned/signless pairs | 54 | 0 | 0 |
| Signed integer to floating point | 2 | 41 | 2 |
| Floating point to integer | 8 | 0 | 0 |
| Floating point to floating point, including packed FP4 | 37 | 41 | 0 |
| **Total** | **101** | **82** | **2** |

The evidence union deliberately includes one-path success. For example,
`si16->ui32` is direct-only, and FP8/HiF8 widening to `f32` is legacy-only
in the original N64 probe. Requiring both paths would discard already
executable pairs. Two packed FP4 widening pairs are trial-only and remain
visibly separate from default-pipeline support.

## Pairs with a complete lowering

| Family | Exact retained pair set | Pairs | Evidence |
| --- | --- | ---: | --- |
| Integer to integer | Every different-width pair among `I8={si8,ui8,i8}`, `I16={si16,ui16,i16}`, and `I32={si32,ui32,i32}` | 54 | N64 dense inventory, integer widening audit, and 473-cell NOSAT/SAT narrowing audit |
| Signed integer to float | `si8->f16`, `si32->f32` | 2 | Dense legacy and same-width/group-slot probes |
| Float to integer | `f32->si16/si32`; `f16->si8/ui8/i8/si16/si32`; `bf16->si32` | 8 | N64 dense inventory and scalar/same-width probes |
| Core float to float | Both directions among `f16`, `bf16`, and `f32` | 6 | Dense, same-width, BF16, group-slot, and spine probes |
| Float to 8-bit float | Each of `f32/f16/bf16` to all six builtin FP8 types; `f32/f16->!pto.hif8` | 20 | N64 legacy successes and FP8 narrowing audits |
| 8-bit float to `f32` | All six builtin FP8 types and `!pto.hif8` as source | 7 | N64 legacy successes and uncovered-FP8 audit |
| Packed FP4 | `!pto.bf16x2` in both directions with each of `!pto.f4E1M2x2` and `!pto.f4E2M1x2` | 4 | Pure returned-`vcvt` opt-in trial; two narrowing pairs also have legacy `ls2->d2` success |

For the integer row, signless `iN` is an exact spelling, not permission to
infer every physical signedness pair. Some successful integer graphs use
bitcasts or an unsigned alias. `si32->si8` is retained because NOSAT has a
complete lowering; SAT is already rejected by the unified verifier.
`si16->si8` similarly has a successful NOSAT stride graph even though its
SAT dense graph fails. These are pair-level witnesses only.

## Pairs without a current physical route

`VPTOVcvtInternal.h` classifies physical `pto.vcvt` types and enumerates
its source/result rows. The direct unified emitter routes only `f16`,
`bf16`, and `f32` through float cast classes; the legacy dispatcher creates
one `extf`, `truncf`, or `sitofp` root for these directions. Neither entry
has a registered multi-step conversion that would bridge the missing
physical row. The 82 pairs below also have no complete cell in the saved
N64 nine-layout inventory. This is an absence claim for the **current
implementation**, not a claim that a future composed conversion is
mathematically impossible.

| Source | Verifier-accepted destinations without current physical route | Pairs |
| --- | --- | ---: |
| `si8` | `bf16`, `f32`, `tf32`, and `Q` | 14 |
| `si16` | `bf16`, `tf32`, and `Q` | 13 |
| `si32` | `f16`, `bf16`, `tf32`, and `Q` | 14 |
| `f16` | `tf32`, `!pto.f8E8M0` | 2 |
| `bf16` | `tf32`, `!pto.f8E8M0`, `!pto.hif8` | 3 |
| `f32` | `!pto.f8E8M0` | 1 |
| `tf32` | `f16`, `bf16`, six builtin FP8 types, `!pto.hif8`, `!pto.f8E8M0` | 10 |
| Each builtin FP8 type and `!pto.hif8` | `f16`, `bf16`, `tf32` | 21 |
| `!pto.f8E8M0` | `f16`, `bf16`, `f32`, `tf32` | 4 |
| **Total** | | **82** |

Here `Q` is the eleven destinations accepted for a signed integer source:
the six builtin FP8 types, `!pto.hif8`, `!pto.f8E8M0`, `!pto.hif8x2`,
`!pto.f4E1M2x2`, and `!pto.f4E2M1x2`. The physical classifier has no
`tf32`, `!pto.f8E8M0`, or `!pto.hif8x2` kind. It has no integer-to-Q
row, no `bf16->!pto.hif8` row, and no 8-bit-float-to-`f16/bf16` row.
The packed FP4 carrier exceptions in the retained set use explicit
`bf16` views and bitcasts; they do not justify widening this table.

## Physical rows without a VMI route

`si16->f16` and `si16->f32` each have a verified one-register physical
`pto.vcvt` row. The integer-widening audit tried 35 and 63 dense cells,
respectively, across N=1/2/4/8/64/128/256 and found no complete direct
or legacy lowering. Legacy creates `pto.vmi.sitofp`, whose verifier accepts
only `si8->f16` and `si32->f32`; direct had no matching graph. This proves
those sampled cells fail. A focused N64 contiguous probe also confirms that
direct lowering leaves a residual `pto.vmi.vcvt` for both pairs, while the
legacy `pto.vmi.sitofp` verifier accepts only `si8->f16` and `si32->f32`.
The executable-pair policy rejects both `si16` pairs. A future
implementation can admit them after adding and testing a complete VMI route.

The same caution applies within retained pairs: N64 failure is not a
pair-wide rejection. FP8 narrowing has successful other N and relations;
integer NOSAT narrowing changes the outcome of several pairs; BF16 and
spine paths admit already assigned special layouts. Neither group-slot
failure for `si8->f16` nor the direct failure of FP8 widening is grounds
to remove those pairs.

## Minimum verifier and synchronization proposal

1. Keep the existing integer-to-integer width rule, floating-to-integer
   contract lookups, equal-lane rule, packed-carrier guards, and attribute
   validation. Preserve the 101 demonstrated pairs.
2. Replace the broad signed-integer-to-float destination test with the
   two-pair allowlist `si8->f16`, `si32->f32`. This rejects 43 pairs without
   a complete VMI route, including the two `si16` physical-only pairs.
3. Gate floating-to-floating pairs by the 37-pair retained set above:
   six core pairs, 20 narrow-to-FP8/HiF8 pairs, seven FP8/HiF8-to-`f32`
   pairs, and four packed FP4 carrier pairs. Reuse existing type-family
   predicates and `lookupVMIFpToFpContract` for packed/same-width cases;
   do not infer support from bit width alone. This rejects 41 more pairs.
4. Give the new pair rejection a source/result-specific diagnostic before
   optional-attribute checks. Keep current specialized diagnostics for
   illegal packed-carrier forms and `si32->si8 SAT` where applicable.

The verifier guard and focused matrix test implement this 185-to-101 pair
boundary. All 101 retained pairs have a
complete pre-assigned-layout witness. It does not
change `rounding`, `saturate`, or `pmode` rules. Some currently accepted
rounding values still exceed the physical contract, notably `bf16->!pto.hif8`
(which this pair guard rejects) and HiF8 rounding on retained pairs;
attribute-level tightening needs a separate exact-cell audit.

The synchronized verification and documentation scope is:

- A verifier matrix test checks all 84 rejected pairs and all 101
  retained pairs, including rejection of both `si16` physical-only pairs.
  The conversion contract matrix uses `si32->f32` for its positive case.
- Run representative complete-lowering tests for each retained family,
  including the 11 NOSAT integer pairs missed by the first-saturation N64
  scan, legacy-only FP8 widening, direct-only `si16->ui32`, and the four
  opt-in FP4 pairs. The existing integer, FP8, same-width, BF16/spine, and
  packed-FP4 focused tests provide those witnesses; no trial success
  should be relabeled as default-pipeline success.
- `docs/isa/vmi-isa/06-convert.md` removes `FP8->f16/bf16`
  from its widening contract and describe the exact currently admitted
  type-pair set. Keep the historical 185-pair inventory as measured
  evidence, with a pointer to this decision if desired. Review any tests
  whose diagnostics currently depend on type classification happening
  before the new pair guard.

Evidence anchors: `lib/PTO/IR/VMI/VMICvt.cpp` (broad classification and
attribute checks), `lib/PTO/IR/VMI/VMIHelpers.cpp` (FP-to-integer and
packed contracts), `lib/PTO/IR/VPTO/vcvt/VPTOVcvtInternal.h` (physical
type rows), `lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp`
(legacy dispatch), and `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp`
(direct class routing). The pair union uses the saved N64 layout JSONL,
[`vcvt-integer-narrowing-exact-matrix.md`](vcvt-integer-narrowing-exact-matrix.md),
[`vcvt-integer-widening-exact-matrix.md`](vcvt-integer-widening-exact-matrix.md),
[`vcvt-fp8-uncovered-layout-audit.md`](vcvt-fp8-uncovered-layout-audit.md),
[`vcvt-gs-spine-bf16-intersection.md`](vcvt-gs-spine-bf16-intersection.md),
and [`pdll-vcvt-fp4-dense-trial.md`](pdll-vcvt-fp4-dense-trial.md).
