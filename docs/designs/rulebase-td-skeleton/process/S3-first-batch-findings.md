<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# S3 first batch: three emitExpr rules through the whole chain

Status: **landed**, emitter behaviour unchanged.  Authority:
[migration-plan-to-product.md](migration-plan-to-product.md) S3 (TD migration
phase 1) and [representation-spec.md](representation-spec.md) (form A).  This
batch is the first product landing of the tool-side form-A work: three
dag-expressible rules declare their emitExpr in the product TD, pto-tblgen
parses and validates the notation at build time, and the checker reconciles the
result with the [VMI-RE] trace.  The emitter keeps its emit declaration and its
rule-id dispatch; **no** emit/emitCount is deleted, no emitFunc is approved and
S4 is not started.

## 1. Encoding choice and the single parse authority

Chosen: **the compact notation stays the only written form, and pto-tblgen is
the only parser.**

* VMIEmitRule gains a string emitExpr field (default empty).  A non-empty value
  opts the record into the build-time parser; an empty value keeps the legacy
  path.  The 61 already reviewed tool-side declarations keep their readability
  verbatim; the three migrated bodies are copied into the TD unchanged.
* The parser, validator and renderer live in
  tools/pto-tblgen/VMIRuleEmitStepsEmitter.cpp (-gen-vmi-emit-steps).  It renders
  VMIEmitSteps.gen.inc, a **data** table (not C++), into the build directory.
  Nothing in the emitter consumes it, so the backend cannot change emission
  behaviour.
* tools/vmi-rulegen reads that table for migrated rules (--emit-steps,
  --check-emit-steps).  Its own textual parser stays only for the declarations
  that are still tool-only, and as the **parity oracle**: the plan text, the TD
  text and the generated table are compared structurally, so the two parsers
  cannot drift silently.

Why not a TableGen-native dag now: the 61 declarations are already reviewed in
this notation, and a second parser is the concrete risk the plan names.  A
native dag can still be evaluated later without changing the reconciliation
surface.

## 2. Implementation points

* **Schema** (lib/PTO/Transforms/VMI/rules/VMICommon.td): the emitExpr field,
  documented as the S3 declaration face.  S4 owns the authority switch and the
  deletion of emit/emitCount.
* **Generator** (tools/pto-tblgen/VMIRuleEmitStepsEmitter.cpp, CMake in
  tools/pto-tblgen/CMakeLists.txt and lib/PTO/Transforms/CMakeLists.txt):
  build-time parse + validation + render.  Diagnostics reuse the checker codes:
  E_PARSE, E_LEAF_UNKNOWN, E_LEAF_ON_DEMAND, E_STRUCTURAL_FOREACH,
  E_STATIC_FOREACH, E_DOMAIN_ON_DEMAND, E_DOMAIN_UNKNOWN, E_FREE_VALUE,
  E_MASK_SCOPE, E_PART_VIEW_MISMATCH, E_PART_COUNT_MISMATCH, E_ARITY_MISMATCH,
  E_FOREACH_CARDINALITY.  A malformed declaration fails the build instead of
  emitting a partial table.
* **Steps table** (VMIEmitSteps.gen.inc, schema vmi-emit-steps/1): one rule
  block per migrated record with the canonical cell, the C4 formula (const,
  coeff, domain) and the ordered statements; values are typed (int:, id:, ref:,
  refi:).  The cell uses the same canonical layout vocabulary as the tool
  (c(), d(2), dls(2,1), ls(2), gs*), so view_for consumes it directly.
* **Checker** (tools/vmi-rulegen/vmi_rulegen/form_a.py, cli.py):
  --check-emit-steps proves table == parsed TD text == declaration text and then
  runs C0-C9 (declared == emitted) on the table program.
  --check-declared-emitted --emit-steps judges a migrated rule on the table and
  flags a declaration/table drift as E_STEPS_PARITY; coverage gaps are
  E_STEPS_COVERAGE, a table rule with no form-A declaration is E_STEPS_UNUSED.

The C4 formula is derived and recorded but not cross-checked against the legacy
emitCount dag: emitCount is sum(step.mult) over the coarse emit list (e.g. one
collapsed Vor entry), while the declaration expands the folding tree and the
psets, so the two counts are different quantities by design.
--check-declared-emitted / --check-emit-steps compare the formula with the
observed [VMI-RE] step counts instead, which is the authoritative check.

## 3. The three rules and the reconciliation

| rule | cell | formula | paths | declared == emitted |
|---|---|---|---|---|
| R_XF_16_32_LS2_C | extf 16->32, src ls(2), dst c() | 1 + ResultChunks | 3 (n=1,2,4) | yes, step-for-step |
| R_TF_32_8_D4_C | truncf 32->8, src d(4), dst c() | 2 + 7*ResultChunks | 1 (n=1) | yes, step-for-step |
| R_TI_32_16_D2_C | trunci 32->16, src d(2), dst c() | 2 + 3*ResultChunks | 1 (n=2) | yes, step-for-step |

Unrolled declared sequence equals the trace for every observed path.  Examples
(op/part):

    R_TF_32_8_D4_C   pset_b32, pset_b8, vcvt/P0, vcvt/P1, vcvt/P2, vcvt/P3, vor, vor, vor   (stepCount 9, n=1)
    R_TI_32_16_D2_C  pset_b32, pset_b16, vcvt/EVEN, vcvt/ODD, vor, vcvt/EVEN, vcvt/ODD, vor (stepCount 8, n=2)
    R_XF_16_32_LS2_C pset_b16, vcvt/EVEN, vcvt/EVEN                                    (stepCount 3, n=2)

The part sets are the C2 views ({P0..P3} for 4x, {EVEN,ODD} for 2x, {EVEN} for
the lane-stride 2x cell) and the Vor arity is #parts - 1 (3, 1, 0).

## 4. Acceptance (seven criteria)

1. **lit** (vmi_new 620 + vpto 630, llvm-lit -j 8): 53 failures, identical to
   /tmp/base_fails.txt (set diff empty).  The 44-failure archive in baseline/ is
   the older four-arm snapshot, not this gate.
2. **Generated artifacts**: one new product VMIEmitSteps.gen.inc (the 34th).
   The 33 pre-existing products are byte-identical; A/B generation with and
   without emitExpr produced identical VMIRuleTable, VMIPredicateTable and
   solver-cost tables, so the new field is a no-op on every existing product.
   (VMIRuleTable.gen.inc differed once against the stale build directory because
   the predicate-table backend from commit 7ed86a651 had not yet been built
   there; the A/B isolates that from this change.)
3. **declared == emitted** for the three rules: --check-emit-steps green, 3/3
   reconciled (section 3).
4. **--check-candidates** unchanged: candidates=144, probes=1063,
   staticDuplicateKeys=0, probeTies=0.  Unit tests 200, 2 failures, both the
   pre-existing test_emission_inventory environmental ones.  approvedEmitFuncs
   stays empty.
5. **--scan-form-a** unchanged: rules 208/61/147; requirements 311/80/231.
6. **[VMI-RE] rule id / variantId** unchanged (no TD def was added, renamed or
   reordered).
7. **Other gates** unchanged and green: --check-predicates (7/7/0/0),
   --check-td-legality (313/313 + 45), --check-classification,
   --check-registries, --check-escape-budget, --check-no-handwritten-emit.
   --check-inventory stays red exactly as DEC-18 accepted it.

## 5. Remaining

* **Batch 2..61**: the other 58 tool-side dag declarations in
  data/process/form-a-declarations.json can be copied into their rules and
  regenerated; the reconciliation surface is already in place.
* **S4** (not started): switch authority to the table, replace the evalEmit
  rule-id chain, delete emit/emitCount.  The generated table deliberately
  carries no C++ so this batch cannot pre-empt that decision.
* **Design decisions still open** (migration plan section 7): the no-trace 71,
  the memory emitFunc vs vocabulary route, variants dedup, and the readability
  acceptance.  None blocks batch 2.

## 6. Reproduce

    cmake --build <ptoas-build> --target ptoas-vmi-rule-tables
    tools/vmi-rulegen/vmi-rulegen --tblgen <llvm-tblgen>
      --emit-steps <ptoas-build>/lib/PTO/Transforms/vmi-rule-tables/VMIEmitSteps.gen.inc
      --check-emit-steps
    tools/vmi-rulegen/vmi-rulegen --tblgen <llvm-tblgen>
      --emit-steps <...>/VMIEmitSteps.gen.inc --check-declared-emitted
    python3 -m unittest discover -s tools/vmi-rulegen/tests
