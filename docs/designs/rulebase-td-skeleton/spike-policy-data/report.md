<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Experiment report: data-ifying the parameter strategy (two families)

Status: **spike runs green (exit 0)**.  Authority tree
**feature/vmi-layout-solver-cost-rework**, worktree
**.work/upstream-port/workspaces/port-upgrade-recon**, actual HEAD **90615236b**.
This is an independent experiment: no product file is modified, the directory is
not in CMake, and deleting it restores the tree.

> Question: a VPTO op can be constructed from ODS (mnemonic, operands, results,
> attributes), but "which parameters does *this* rule pass" currently lives in
> C++ helpers.  For family (1) mask prefix and family (2) the packed bf16x2
> view, can that policy be declarative data, and can one generic constructor
> reproduce the legacy SSA?

## 0. One-page answer

| | family (1) mask prefix | family (2) packed bf16x2 view |
|---|---|---|
| data form | a **prefix table** (supported lanes, all-false token, PAT_VL template, runtime fallback), a **gated prefix table** (PAT_ALL at the part width), and a **lookup/default** for the truncf token | **type attributes** packed=2/of=bf16 on the type-table entry, plus a **packed-view** policy kind (detect, unpack op, wrap op) |
| Q1 fully declarative? | yes, as closed derivation kinds; 730 differential checks, 0 mismatch | yes; the view type is derived generically from the packed/of attributes |
| Q2 SSA identical? | yes, 2 real rules isomorphic to captured real IR + golden trace | yes, 3 real rules isomorphic to captured real IR + golden trace |
| Q3 remaining C++ | plan skeletons (per structural shape) + the derivation evaluator (5 measured lines for the two current derivations); 87 measured legacy policy lines replaced | same evaluator; createRuleVcvtResult is the largest replaced item (33 lines) |
| Q4 new same-family rule | **0 C++** (framework digest stable) | **0 C++** (framework digest stable) |
| Q4 new type | n/a | **1 data entry** (f16x2 probe; framework digest stable) |

## 1. Method and evidence base

Command (exit 0, writes **data/results.json**):

~~~bash
python3 code/run_experiment.py --repo <authority-tree>
~~~

Three independent evidence layers:

1. **Policy differential (X1).** The data evaluator is compared, over a full
   sweep, against a direct hand transcription of the C++ helper bodies
   (**code/legacy_policy.py**, anchored below).
2. **Real-IR isomorphism (X2/X3).** The generic constructor's SSA is compared
   against real **pto-test-opt** output captured under **data/oracle/** (the
   full pass pipeline from the lit RUN line), using order-insensitive
   isomorphism on (op, operands, result types, set attributes, result slots).
3. **Golden trace (X2/X3).** The emitted (op, part) multiset is compared against
   the frozen **[VMI-RE]** shadow trace in
   **tools/vmi-rulegen/data/process/emit-golden.json**.

## 2. Family (1): the mask-prefix policy as data

Data (**data/policy.json**):

~~~json
{ "name": "getStaticPrefixPattern", "kind": "prefix_table",
  "params": ["activeLanes"], "all_false": "PAT_ALLF",
  "supported_lanes": [1,2,3,4,8,16,32,64,128],
  "vl_template": "PAT_VL{lane}",
  "fallback": { "kind": "runtime", "op_template": "pto.plt_b{bits}" } }
{ "name": "getPrefixPattern", "kind": "prefix_table_gated",
  "params": ["activeLanes","lanesPerPart"],
  "all_false": "PAT_ALLF", "all_true": "PAT_ALL",
  "base": "getStaticPrefixPattern" }
{ "name": "getGroupSlotTruncPrefixToken", "kind": "lookup_default",
  "params": ["slots"],
  "table": [ { "when": { "op":"eq", "param":"slots", "value":1 }, "value":"PAT_VL1" } ],
  "default": "PAT_VL8" }
~~~

The three kinds above are the whole evaluator (**code/policy.py**).  A new
*parameter* (lanes, tokens, the truncf default) is data; a new *kind* is the
only thing that needs evaluator code, and it lives in one place.

**X1 result: 730 checks, 0 mismatches** over activeLanes in [-4, 140],
lanesPerPart in {16, 32, 64, 128}, and slots in {1, 2, 3, 4, 8}, against the
transcription of:

| legacy helper | anchor |
|---|---|
| kSupportedPatVLLanes | VMIToVPTOConversionInternals.cpp:22 |
| getStaticPrefixPattern | VMIToVPTOConversionInternals.cpp:1001-1009 |
| getPrefixPattern | VMIToVPTOConversionInternals.cpp:1011-1020 |
| getGroupSlotTruncPrefixToken | VMIRuleEmitter.cpp:271-273 |
| activeLanes = slots*laneStride | VMIRuleEmitter.cpp:2691, 3011, 3251 |

Note the known divergence is preserved, not hidden: the truncf token maps every
slots != 1 to PAT_VL8, while getStaticPrefixPattern(slots) would give
PAT_VL2/3/4 for slots in {2,3,4}.  Each family keeps its own token; unifying
them needs ISA evidence (see b3-derivation-findings.md).

## 3. Family (2): the packed bf16x2 view as type attributes

Data: the type table carries the packing (**data/types.json**):

~~~json
"bf16x2": { "kind":"vreg", "elem":"bf16", "elem_bits":16, "packed":2, "of":"bf16" }
~~~

and the policy declares only how to expose and re-wrap it
(**data/policy.json**):

~~~json
"packed_view": { "kind":"packed_view", "detect": { "attr":"packed", "gt":1 },
                 "unpack_op":"pto.vbitcast", "wrap_op":"pto.vbitcast" }
~~~

The evaluator derives the view from the attributes, with no bf16 literal in
code: **view = TypeDef(lanes * packed, elem = of)**.  So bf16x2 (64 lanes)
becomes 128xbf16, and a new packed type is a type-table row.

## 4. Generic ODS-derived construction

**data/ods-ops.json** is produced by **code/ods_metadata.py** from
**llvm-tblgen --dump-json include/PTO/IR/PTOOps.td** (LLVM 19.1.7; the parse
feasibility was established in
[../process/ods-primitive-derivation-feasibility.md](../process/ods-primitive-derivation-feasibility.md)).
For each of the 9 ops the constructor reads the mnemonic, the ordered value
operands, the ordered attributes and the result count, then:

- orders operands by the ODS argument order and rejects an unbound operand
  (**pto.plt_b16: unbound ODS operand scalar** is a real rejection observed
  during development);
- rejects an attribute the ODS does not declare;
- checks the result count against the ODS results.

There is **no per-op and no per-family builder**: pset, plt, vcvt, vbitcast and
vor all pass through **Constructor.build** in **code/emit.py**.

## 5. SSA isomorphism against the legacy path

The five real rules below are emitted from data alone and compared with the
captured real IR (data/oracle/*.ir) and the golden trace.

| rule | plan | nodes | iso | trace |
|---|---|---:|---|---|
| R_TF_BF16_F32_GS_ELEM | group_slot_trunc_elementwise | 5 | yes | yes |
| R_TI_16_8_GS_LANE | group_slot_active_lanes | 2 | yes | yes |
| R_TF_BF16X2_F4_C_LS4 | narrow_lane_stride_single | 3 | yes | yes |
| R_TF_BF16X2_F4_D4_C | narrow_with_parts | 13 | yes | yes |
| R_XF_8_32_LS4_C_F4 | packed_widen_lane_stride_single | 3 | yes | yes |

The captured IR also independently confirms the policy outputs in text:
**pto.pset_b32 "PAT_VL1"** for the group-slot truncf elementwise rule,
**pto.pset_b16 "PAT_VL8"** for the trunci active-lane rule,
and a group-slot path emits **pto.pset_b32 "PAT_VL32"** in the gs1 broadcast
function (the exact producing rule there is 待查; the static-table policy covers
32), and the packed views **vbitcast !pto.vreg<64x!pto.bf16x2> -> !pto.vreg<128xbf16>**
(source) and **vbitcast !pto.vreg<128xbf16> -> !pto.vreg<64x!pto.bf16x2>**
(result).

**Negative control (the check has discriminating power).** Removing lane 8 from
the static table (so the rule falls to the runtime plt route) is rejected, and
setting bf16x2's of to f32 (so the view type is wrong) is rejected.  Both are
recorded under negative_control in data/results.json.

## 6. Q3: the C++ that remains, itemized and measured

**Replaced by data (measured on the authority tree, X5).**

| symbol | file | lines |
|---|---|---:|
| kSupportedPatVLLanes | VMIToVPTOConversionInternals.cpp | 1 |
| getStaticPrefixPattern | VMIToVPTOConversionInternals.cpp | 9 |
| getPrefixPattern | VMIToVPTOConversionInternals.cpp | 10 |
| createPrefixMaskForActiveLanes | VMIToVPTOConversionInternals.cpp | 18 |
| getGroupSlotTruncPrefixToken | VMIRuleEmitter.cpp | 3 |
| vmiRuleNarrowSourceViewType | VMIRuleEmitter.cpp | 9 |
| createRuleVcvtResult (packed-result route inside) | VMIRuleEmitter.cpp | 33 |
| activeLanes inline selection (3 sites) | VMIRuleEmitter.cpp | 3 |
| isPTOBF16x2Type predicate definition | PTOTypeUtils.cpp | 1 |
| **total** | | **87** |

**Remaining, and does it grow with rule count?**

1. **Shared plan skeletons** (group_slot_trunc_elementwise,
   group_slot_active_lanes, narrow_with_parts, narrow_lane_stride_single,
   packed_widen_lane_stride_single).  They are per *structural shape*, not per
   rule.  In the product these already exist as the eval* plans in
   VMIRuleEmitter.cpp; the spike's versions are in code/emit.py.
2. **The derivation evaluator** (the closed kinds).  In the current product the
   registered-derivation dispatch measures **5 lines** in
   VMIRuleStepInterpreter.cpp (the array and the if/else at :350-351, :402-405).
   Adding the prefix_table_gated and packed_view kinds adds a bounded evaluator
   at the same fixed location.
3. **The ODS metadata backend** (build-time, one-time).  Not built here:
   the spike reads llvm-tblgen --dump-json instead of linking MLIRTableGen (the
   remaining step identified in ods-primitive-derivation-feasibility.md).

**Growth:** a new same-family rule and a new type are **0 C++**; a new policy
*kind* is one evaluator at a fixed location; a new structural shape is one plan.

## 7. Q4: measured extension diffs

**X4, framework digest stable: true.**  The digest is SHA-256 over
code/*.py, and it does not change when the probes are added.

| probe | change | emitted |
|---|---|---|
| PROBE_GS_TRUNC_SLOTS8 | same plan, slots=1 -> 8 | pset pattern **PAT_VL8**, 5 nodes |
| PROBE_GS_ACTIVE_LANES_32 | same plan, slots*laneStride=32 | pset pattern **PAT_VL32**, 2 nodes |
| PROBE_PACKED_F16X2_SOURCE | one new type row f16x2 | pset_b16 + **vbitcast to 128xf16** + vcvt, 3 nodes |

The first two are data rows in **data/rules-probe.json**; the third adds the
single row in **data/types-probe-f16x2.json**.  No code file changes.

## 8. Limits (what this does not establish)

1. **Not MLIR.**  The model is a typed SSA graph, not the MLIR type system;
   real type legality and verifier behaviour are out of scope.
2. **Oracle boundary is chosen.**  The captured subgraph is the backward slice
   from a designated result slot; forcing an input boundary (for example the
   pre-pairing vbitcast in the contiguous test) is a deliberate annotation, not
   an automatic rule-plan boundary detector.
3. **Hand-transcribed policy oracle.**  code/legacy_policy.py mirrors the C++
   control flow by hand; it is a second implementation, not the running product.
4. **The plan skeletons are Python here.**  The spike proves the *policy* is
   data; it does not claim the product eval* skeleton can be deleted without the
   byte-diff/CA-model migration gate.
5. **No numeric or simulator oracle.**  Only SSA shape is compared; hardware
   numerics and mask semantics still need the CA model / golden route.

## 9. Reproduction

~~~bash
python3 code/ods_metadata.py --repo <authority-tree> --out data/ods-ops.json
python3 code/run_experiment.py --repo <authority-tree>   # exit 0
~~~

Oracle IR capture (built pto-test-opt, LLVM 19.1.7):

~~~bash
pto-test-opt test/lit/vmi_new/<test>.pto \
  -vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment \
  -vmi-layout-assignment -vmi-to-vpto > data/oracle/<name>.ir
~~~

The tests used are vmi_to_vpto_truncf_bf16x2_d4_packed4.pto,
vmi_to_vpto_truncf_bf16x2_to_f4x2_contiguous.pto,
vmi_to_vpto_extf_f4x2_to_bf16x2_ls4.pto, vmi_to_vpto_gs1_consumer_matrix.pto
and vmi_layout_assignment_trunci_lane_stride.pto.
