<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Product plan: replace the helper-name derivation with policy data

> Supersedes the conservative form committed in
> `d3b7d4fa9` ("register the helper name and call it"): the derivation
> parameters themselves become data.  Target shape is
> [spike-policy-data/data/policy.json](../spike-policy-data/data/policy.json) and
> its single closed evaluator
> [spike-policy-data/code/policy.py](../spike-policy-data/code/policy.py).
> This file is the product implementation plan; it changes no code.

## 0. Goal

Adding a **parameter** of an existing derivation kind is a data edit (0 C++).
Only a genuinely new **kind** (new semantics) adds evaluator code - and that is
one registered kind, the same nature as a primitive registration.  No derivation
may test a rule id or a rule family.

Concretely, the acceptance measurements are:

| extension | allowed change | target |
|---|---|---|
| a same-family rule with a different `slots` | rule data | 0 C++ |
| a new supported prefix value (e.g. `N=256`) | policy data | 0 C++ |
| a new packed type (`f16x2`) | type row (+ type-system plumbing) | data row; framework 0 |

## 1. Data form

Four closed **kinds**, mirroring `policy.json`:

| kind | current C++ it replaces | data fields |
|---|---|---|
| `prefix_table` | `getStaticPrefixPattern` (`VMIToVPTOConversionInternals.cpp:1001`), incl. `kSupportedPatVLLanes` (:22) | `all_false`, `supported_lanes`, `vl_template`, `fallback\{runtime op_template\}` |
| `prefix_table_gated` | `getPrefixPattern` (:1011) | `all_false`, `all_true`, `base` |
| `lookup_default` | `getGroupSlotTruncPrefixToken` (`VMIRuleEmitter.cpp`, extracted in `d3b7d4fa9`) | `table[\{when,value\}]`, `default` |
| `packed_view` | `createRuleVcvtResult` (`VMIRuleEmitter.cpp:2013`) + `vmiRuleNarrowSourceViewType` (:2115) | `detect\{attr,gt\}`, `unpack_op`, `wrap_op` |

The predicate matcher is closed too: `eq`, `in`, `le`, `ge`.

**Where the data lives (to satisfy "0 C++" for a new value)**: a new TD record
class `VMIDerivation` (`lib/PTO/Transforms/VMI/rules/VMICommon.td`) plus a
pto-tblgen backend `-gen-vmi-derivation-table` (new
`tools/pto-tblgen/VMIDerivationEmitter.cpp`, registered like
`VMIRuleTableEmitter.cpp`) emitting `VMIDerivationTable.gen.inc` beside the
other 35 tables.  A hand-written C++ table would still be a C++ edit for a new
value and does not meet the goal.

## 2. Generic evaluator (the only new code)

Add one evaluator in `VMIRuleStepInterpreter.cpp` (beside
`vmiRuleStepEvaluatePattern`): look up the derivation record by name, dispatch
on **kind**, evaluate the arguments from closed facts.  `derive(name, args)`
recurses for `base` (the gated kind).  Then:

- `getStaticPrefixPattern(int64_t)` -> evaluate the `prefix_table` record; the
  out-of-range case returns "needs a runtime op" (the `plt_b{bits}` fallback).
- `getPrefixPattern(int64_t,int64_t)` -> evaluate the `prefix_table_gated` record.
- `getGroupSlotTruncPrefixToken(int64_t)` -> evaluate the `lookup_default` record.
- `createPrefixMaskForActiveLanes` keeps only its fixed dispatch
  (all-false / static token / runtime `createRuntimePrefixMask`).
- `kSupportedPatVLLanes` is deleted; its values are data.

## 3. packed_view (family 2)

Add `packed`/`of` as type attributes on the packed element type and a
`packed_view` policy record; `createRuleVcvtResult`/ `vmiRuleNarrowSourceViewType`
consult the record (`detect`, `unpack_op`, `wrap_op`) instead of
`isPTOBF16x2Type` branches.  The view type is derived from the type attributes.

## 4. Acceptance per batch

1. 35 `vmi-rule-tables/*.gen.inc`: byte-identical except the new
   `VMIDerivationTable.gen.inc`; every existing-table diff line explained.
2. lit 2016/53 failure-name set identical to `/tmp/base_fails.txt`; unit tests
   no new failures; compliance 0/0.
3. **SSA isomorphism** on op+operands+types+result slots, order-insensitive,
   aligned with a `[VMI-RE]` golden trace.  Negative controls (perturb the
   prefix table and the packed view) must be judged non-isomorphic.
4. X4 measurements: different-slots rule, `N=256` (0 C++), `f16x2` (one row).

## 5. Known divergence (unchanged)

`getGroupSlotTruncPrefixToken` maps every `slots != 1` to `PAT_VL8`, while
`getStaticPrefixPattern(slots*laneStride)` maps a supported `n` to
`PAT_VLn`; they agree for `slots in {1,8}` with `laneStride == 1` and can
diverge otherwise.  Keep each family's data token; do not unify here.

## 6. Runtime prefix (Plt) status

The out-of-range fallback stays the `pto.plt_b{bits}` primitive
(`createRuntimePrefixMask`, `VMIToVPTOConversionInternals.cpp:882`); it is
**not** exercised by the golden trace and is marked unverified.

## 7. Batch order

1. B4a: `VMIDerivation` TD + backend + generated table + generic evaluator,
   wire the three prefix derivations; no rule flip.  Verify tables/lit/unit/compliance.
2. B4b: migrate the group-slot mask rules (extui/extsi/trunci/truncf as declared)
   to the data derivations; verify SSA iso + lit.
3. B4c: `packed_view` type attributes + policy record; migrate the packed
   bf16x2 rules.
4. Then resume: pattern into `[VMI-RE]` trace + reconcile -> unpack `part` ->
   multi-result -> operand ids + SSA isomorphism -> delete the legacy path.
