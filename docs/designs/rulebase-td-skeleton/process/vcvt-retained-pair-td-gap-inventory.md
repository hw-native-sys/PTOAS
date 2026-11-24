<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Retained `vcvt` pairs versus opt-in TD coverage

This inventory compares the [92 currently retained type pairs](vcvt-type-pair-tightening-audit.md)
with the current [trial TD](../../../../lib/PTO/Transforms/VMIToVPTO/VMICvtTrialPatterns.td).
The original pair survey used the published compiler-IR audits and TD source;
the contiguous-stride integer-narrowing addition was also tested against a
rebuilt binary. A retained pair needs one complete pre-assigned-layout witness,
possibly on the opt-in trial. Neither pair retention nor a TD signature proves
every attribute, layout, element count, numerical result, or allocator route.
Here `c`, `dK`, and `lsK` mean contiguous, deinterleaved K, and lane stride K.

## Pair-level boundary

| Retained family | Pairs | Pairs with a TD witness | Retained pairs still outside TD |
| --- | ---: | ---: | --- |
| Different-width integer to integer | 45 | 6 same-signedness widening pairs, 3 unsigned-to-signless widening pairs, all 9 cross-signedness direct-only widening pairs, and 27 narrowing pairs | None at pair level |
| Signed integer to float | 2 | `si32->f32`, `si8->f16` | None at pair level |
| Float to integer | 8 | All eight pairs, including `f16->i8/si32` and `bf16->si32` | None at pair level |
| Core float to float | 6 | All six directions among `f16/bf16/f32` | None at pair level |
| Float to FP8/HiF8 | 20 | All 20 pairs; the 12 noncanonical builtin FP8 pairs have SAT-only trial witnesses | None at pair level |
| FP8/HiF8 to `f32` | 7 | All seven sources | None at pair level |
| Packed FP4 carrier | 4 | All four | None at pair level; two widening pairs are trial-only |
| **Total** | **92** | **92** | **0** |

The six widening integer TD pairs are exactly the 108 [widening trial](vcvt-integer-widening-pdll-trial.md)
cells in [TD lines 196-258](../../../../lib/PTO/Transforms/VMIToVPTO/VMICvtTrialPatterns.td).
The 17 unsigned-to-signless widening cells cover `ui8->i16 c->d2`,
`ui8->i32 c->d4`, and `ui16->i32 c->d2`, with one unsigned physical `vcvt`
and one signless `vbitcast` per output part. The
[focused trial](../../../../test/lit/vmi_new/vmi_to_vpto_vcvt_unsigned_signless_widen_matrix_trial.pto)
checks their full direct, legacy, and trial VPTO output.
The 18 `si16->ui32` widening rows cover `ls2->c`, `c->d2`, and `d2->d4`.
Their [focused trial](../../../../test/lit/vmi_new/vmi_to_vpto_vcvt_si16_ui32_direct_matrix_trial.pto)
compares complete direct and trial VPTO while separately asserting the known
legacy verifier failure; those rows do not have a legacy witness.
The 29 `si16->i32` and `ui16->si32` widening rows use the same three
`si16` layouts and the two split `ui16` layouts, respectively. Their
[focused trial](../../../../test/lit/vmi_new/vmi_to_vpto_vcvt_cross_signed_16_32_direct_matrix_trial.pto)
checks complete direct/trial VPTO equality and separate legacy failures;
neither pair has a legacy witness at these cells.
The 21 `ui8->si16/si32` and `si8->i32` widening rows reuse existing fixed
PDLL graphs at `c->d2`, `d2->d4`, and `c->d4`. Their
[focused trial](../../../../test/lit/vmi_new/vmi_to_vpto_vcvt_cross_signed_8_reuse_matrix_trial.pto)
requires a PDLL trace and complete direct/trial VPTO byte equality, while
checking all 21 legacy verifier failures separately. A further 68 exact rows
cover the remaining direct-success cells of the [six-pair audit](vcvt-six-cross-signed-widen-audit.md):
`si8->ui16/i16` at `ls2->c`, `c->d2`, `d2->d4`; `si8->ui32/i32` at
`ls4->c`, `ls2->d2`; and `ui8->si32` at `ls2->d2`. The
[focused trial](../../../../test/lit/vmi_new/vmi_to_vpto_vcvt_six_cross_signed_widen_matrix_trial.pto)
checks their exact roots, mandatory graph traces, complete byte-identical
direct/trial VPTO, physical part and source order, 68 legacy verifier failures,
and nine excluded shapes or attributes. Together with the prior 21 rows, this
covers the audit's 89 direct-success cells; unsuccessful sampled layouts,
numerical equivalence, device execution, and allocator-selected layouts are
outside this result.
The 27 narrowing pairs now have 294 exact contiguous-stride, 144 `d2->c`,
and 35 `d4->c` SAT/NOSAT rows, checked against direct, legacy, and trial
VPTO output by the [stride trial](../../../../test/lit/vmi_new/vmi_to_vpto_vcvt_integer_narrow_exact_matrix_trial.pto),
[d2 trial](../../../../test/lit/vmi_new/vmi_to_vpto_vcvt_integer_narrow_d2_matrix_trial.pto),
and [d4 trial](../../../../test/lit/vmi_new/vmi_to_vpto_vcvt_integer_narrow_d4_matrix_trial.pto).
The 468-cell [integer-result trial](pdll-vcvt-integer-narrow-trial.md)
is **float-to-integer**, not integer-to-integer narrowing. The same-width
280-cell [matrix](vcvt-samewidth-attribute-matrix.md) covers five pair
directions; the other core directions have [TD widening/narrowing rows](../../../../lib/PTO/Transforms/VMIToVPTO/VMICvtTrialPatterns.td)
at lines 156-193 and 261-270. Pair counts above are set counts, not sums
of those overlapping cell matrices.
The three newly covered float-to-integer pairs add 83 pre-assigned-layout
signatures and 166 default/explicit-rounding TD roots. The
[focused trial](../../../../test/lit/vmi_new/vmi_to_vpto_vcvt_f16_bf16_integer_trial.pto)
checks 1,572 cases: omitted or `R/A/F/C/Z` rounding, both legal saturation
values where required, and pmode omitted or `zero`. All have one trial trace,
complete VPTO, and exact physical graph, part, mask, arity, and attribute
checks. `f16->i8` has 312 legacy/trial equal cases and no complete direct
witness; `f16->si32` has 420 direct/trial equal cases; `bf16->si32` has 840.
The 13 shared N/layout signatures for each `si32` pair yield 468
direct/legacy/trial equal attribute cases. The pmode-plus-explicit-rounding
cross product is new focused-trial evidence beyond the
[source audit](vcvt-f16-bf16-integer-exact-matrix.md).
The `si8->f16` trial adds 11 plain `c->d2` and `d2->d4` cells across the
allowed counts, reusing the fixed split rewrites; the
[focused test](../../../../test/lit/vmi_new/vmi_to_vpto_vcvt_si8_f16_split_matrix_trial.pto)
compares complete direct, legacy, and trial VPTO. `pmode="zero"` succeeds
through fallback but does not match these attribute-free roots.
The 12 [noncanonical builtin FP8 narrowing pairs](vcvt-fp8-noncanonical-narrow-audit.md)
have 364 SAT-only trial cells at their audited `c->ls4/ls2` layouts and
rounding modes. Their [focused trial](../../../../test/lit/vmi_new/vmi_to_vpto_vcvt_fp8_noncanonical_narrow_matrix_trial.pto)
compares complete legacy/trial VPTO and excludes f16/bf16 `H` and `NOSAT`.
The 133 previously legacy-only FP8/HiF8-to-`f32` widening cells now have
76 TD roots using seven fixed PDLL graphs: `c->c` (49 cells), `c->d2`
(35), and `ls2->c` (49). The [CC](../../../../test/lit/vmi_new/vmi_to_vpto_vcvt_fp8_cc_one_trial.pto),
[CD2](../../../../test/lit/vmi_new/vmi_to_vpto_vcvt_fp8_cd2_two_trial.pto),
and [LS2](../../../../test/lit/vmi_new/vmi_to_vpto_vcvt_fp8_ls2_matrix_trial.pto)
tests require a PDLL trace and complete legacy/trial VPTO byte equality.
The [integration record](vcvt-fp8-remaining-widen-trial.md) gives the
physical graph and exclusion boundaries.

## Exact-cell evidence and next gaps

| Evidence class | Audited cells and current TD boundary | Remaining executable cells in that audit |
| --- | --- | --- |
| Direct + legacy + trial | All 280 same-width attribute cells, 108 six-pair integer widening cells, 17 unsigned-to-signless widening cells, 468 three-pair float-to-integer narrowing cells, 468 shared `f16/bf16->si32` attribute cases, all 473 audited integer-to-integer narrowing cells, and 11 `si8->f16` split cells have complete VPTO equality. | Other counts, layouts, attributes, and pairs are not implied by these successes. |
| Legacy + trial | `f16->i8` has 312 exact attribute cases at `c->ls2/d2->c`, with direct still unable to emit complete VPTO. Canonical FP8/HiF8 narrowing has 448 `c->ls4/ls2` cells, 384 `d2->ls2/c` cells, and **another** 232 `d4->c/c->c` cells with legacy/trial equality. The 12 noncanonical builtin FP8 narrowing pairs add 364 SAT-only `c->ls4/ls2` cells. FP8/HiF8-to-`f32` widening has **217 cells** across the five audited relations. | Other layouts, attributes, and counts are not implied by these sampled successes. |
| Direct + legacy, outside TD | The [140 BF16/same-layout and spine cells](vcvt-bf16-spine-physical-graphs.md) and [146 group-slot cells](vcvt-group-slot-physical-graphs.md) have equal captured direct/legacy graphs, but these exact physical graphs/layouts are not TD rows. | Candidate graphs need exact root attributes, arity, masks, and SSA order before trial registration. |
| Direct + trial, legacy fails | `si16->ui32` and `si16->i32` each have 18 exact widening cells, `ui16->si32` has 11, and the six 8-bit-source pairs add 89, with complete direct/trial VPTO equality; all 136 fail legacy's widening verifier. The new `f16/bf16->si32` trial also covers 792 direct-only attribute cases at sampled same-layout signatures. | The trial is opt-in and does not repair the legacy path or prove allocator selection. |
| Direct-only, outside TD | The group-slot audit has 26 direct-only cells. | These executable witnesses still need exact trial roots and graphs. |
| Legacy-only | None remain in the 133-cell FP8/HiF8 widening audit. | Other layouts, attributes, and counts remain unclassified by that sampled audit. |
| Trial-only | Packed FP4 has 294 tested physical graphs; only 12 `ls2->d2` signatures match legacy bytes, while raw direct leaves all 84 distinct signatures residual. | The other FP4 signatures have no default-path equivalence claim. |

The 133 widening cells are the **sampled** successes in the
[uncovered-layout audit](vcvt-fp8-uncovered-layout-audit.md), not an exhaustive
all-layout count. Their bitcast/pack/merge graphs differ from the earlier 84 trial
cells. The [next-graph audit](vcvt-fp8-narrow-next-graph-audit.md) establishes
that its 232 cells are additional to the initial
[448-cell narrow trial](vcvt-fp8-narrow-pdll-trial.md), and the separate
[384-cell d2 trial](vcvt-fp8-narrow-d2-pdll-trial.md) is another relation.
The focused test count guards are
[`check_vcvt_fp8_narrow_trial.py:202`](../../../../test/lit/vmi_new/Inputs/check_vcvt_fp8_narrow_trial.py#L202),
[`check_vcvt_fp8_narrow_d2_trial.py:204`](../../../../test/lit/vmi_new/Inputs/check_vcvt_fp8_narrow_d2_trial.py#L204),
[`check_vcvt_fp8_narrow_next_trial.py:197`](../../../../test/lit/vmi_new/Inputs/check_vcvt_fp8_narrow_next_trial.py#L197),
and [`check_vcvt_integer_widen_trial.py:134`](../../../../test/lit/vmi_new/Inputs/check_vcvt_integer_widen_trial.py#L134).

## FP8 spellings and allocator boundary

The [widening TD](../../../../lib/PTO/Transforms/VMIToVPTO/VMICvtTrialPatterns.td)
at lines 447-482 groups source spellings as
`{f8E4M3,f8E4M3FN}`, `{f8E4M3FNUZ,f8E4M3B11FNUZ}`,
`{f8E5M2,f8E5M2FNUZ}`, and `{!pto.hif8}`. One TD row for a
two-spelling group matches two source-type cells: four row groups per
count/layout yield 84 tested cells across seven actual source types. In
contrast, narrowing roots bind exact destination spellings. The four other
builtin FP8 destinations now have SAT-only TD rows for the audited
`c->ls4/ls2` layouts; `NOSAT`, `pmode`, and other layouts are outside those
rows' measured boundary.

The trial layout JSON is a signature projection, not an allocator candidate
table. The [v2 route](vcvt-pdll-layout-cost-v2-route.md) documents the
missing attribute/graph certification and allocator reader; the current
[layout planner](../../../../lib/PTO/Transforms/VMI/VMILayoutPlanner.cpp)
skips unified `VMICvtOp`. All rows here refer to pre-assigned layouts and
opt-in matching. No row count should be reported as automatic selection.
