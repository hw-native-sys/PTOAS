<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Process record: policy-data derivation experiment (spike)

> Independent spike.  Output lives in
> [../spike-policy-data/](../spike-policy-data/).  No product path is touched.
> Authority tree feature/vmi-layout-solver-cost-rework, worktree
> .work/upstream-port/workspaces/port-upgrade-recon, HEAD 90615236b.

## 1. Why

The rulebase work established that a VPTO op is constructible from ODS (name,
operands, results, attributes; see
[ods-primitive-derivation-feasibility.md](ods-primitive-derivation-feasibility.md)).
What was still C++ was the **parameter strategy**: given a rule and its bound
layout facts, which mask pattern, which type view, which bitcast.  The question
of this spike is whether that strategy can be declarative data, and what C++
cannot be removed.

## 2. Scope boundary

- The spike is a self-contained Python model under spike-policy-data/.
- It reads the product only as an **input/oracle**: llvm-tblgen on the ODS
  source, captured pto-test-opt IR, and the frozen golden trace.
- It writes **no** product file, adds no CMake entry, and changes no test.
- B3 (the truncf token extraction) is treated as prior art and is now
  committed (d3b7d4fa9); the spike does not depend on the B3 changes.

## 3. Method

| layer | what it proves | artifact |
|---|---|---|
| X1 policy differential | the data evaluator equals the C++ helper bodies over a sweep | code/legacy_policy.py vs code/policy.py |
| X2/X3 SSA isomorphism | data + generic ODS construction emits the legacy SSA | captured real IR + golden trace |
| X4 extension probes | a same-family rule and a new type are data-only | data/rules-probe.json, data/types-probe-f16x2.json |
| X5 C++ surface | how many legacy lines the data replaces | data/results.json |
| negative control | the isomorphism check actually discriminates | data/results.json |

## 4. Anchors

| anchor | file:line | role |
|---|---|---|
| kSupportedPatVLLanes | VMIToVPTOConversionInternals.cpp:22 | family (1) table |
| getStaticPrefixPattern | VMIToVPTOConversionInternals.cpp:1001 | family (1) |
| getPrefixPattern | VMIToVPTOConversionInternals.cpp:1011 | family (1), gated |
| createPrefixMaskForActiveLanes | VMIToVPTOConversionInternals.cpp:938 | family (1) dispatch |
| createRuntimePrefixMask | VMIToVPTOConversionInternals.cpp:882 | plt_b8/16/32 fallback |
| getGroupSlotTruncPrefixToken | VMIRuleEmitter.cpp:271 | family (1) truncf token |
| activeLanes = slots*laneStride | VMIRuleEmitter.cpp:2691,3011,3251 | family (1) |
| createRuleVcvtResult | VMIRuleEmitter.cpp:2021 | family (2) packed result |
| vmiRuleNarrowSourceViewType | VMIRuleEmitter.cpp:2123 | family (2) packed source |
| isPTOBF16x2Type | PTOTypeUtils.cpp:43 | family (2) predicate |

## 5. Findings

1. Both families' parameter strategies fit a small closed set of derivation
   **kinds** (prefix_table, prefix_table_gated, lookup_default, packed_view).
   The tables and the tokens are data; the kinds are the only code.
2. A single ODS-derived constructor handles pset/plt/vcvt/vbitcast/vor with no
   per-op builder; the ODS dump provides operand order, attribute names and
   result counts.
3. Five real rules emit SSA isomorphic to real pto-test-opt IR and match the
   golden [VMI-RE] trace.
4. The measured legacy policy surface is 87 lines; the fixed generic surface
   (current derivation dispatch) is 5 lines and does not grow with rule count.
5. A new same-family rule and a new packed type are data-only (framework digest
   stable across the probes).
6. The truncf token and getStaticPrefixPattern(slots) genuinely diverge for
   slots in {2,3,4}; the data keeps each family's token.

## 6. Open items / to check (待查)

1. **ODS backend not built.**  The spike reads llvm-tblgen --dump-json; the
   product still needs the MLIRTableGen backend (link MLIRTableGen + include
   dirs + one emitter) identified in ods-primitive-derivation-feasibility.md.
2. **Plan skeletons are Python.**  The product eval* skeleton deletion still
   needs the byte-diff / CA-model migration gate; this spike does not claim it.
3. **Oracle boundary annotation.**  The backward-slice boundary is chosen by the
   case data (forced inputs); an automatic rule-plan boundary detector is 待查.
4. **Numeric/mask semantics** are not exercised; only SSA shape is compared.

## 7. Commits

- 380dced70 docs(vmi-rulebase): add policy-data derivation spike for
  mask-prefix and packed-bf16x2 (code, data, oracle IR, README, report)
- ea4ca0a76 docs(vmi-rulebase): record the policy-data derivation experiment
  process (this file)
- docs(vmi-rulebase): tighten the policy-data spike's two unverified claims
  (B3 is committed; the PAT_VL32 attribution is marked 待查)

## 8. Next steps

1. If the direction is accepted, add the two missing derivation kinds to
   VMIRuleStepInterpreter.cpp behind the closed-kind table, and route the
   trunci/extsi/extui group-slot rules through
   getStaticPrefixPattern(slots*laneStride) as data.
2. Build the ODS backend as a separate, independently verifiable change.
3. Only then run the shadow/drive migration gate per design section 4.2.
