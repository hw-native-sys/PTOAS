<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Form A feasibility report and the C0-C9 checker

Status: implementation record for the form-A checker plus the two declaration
lists. Authority:
[representation-spec.md](representation-spec.md) (form A: dag + let, a single
ForEach, exactly-one-of {emitExpr, emitFunc}) and its
[appendix C](representation-spec-form-A-samples.md). Evidence:
tools/vmi-rulegen/data/process/emission-inventory.json (the [VMI-RE] trace),
requirements.json (360 items), decisions.json (approvedEmitFuncs).

No emitFunc is approved by this work. No .td, generated product or product
C++ is touched.

> **词表注记（DEC-12 / DEC-14，均已批准）**：本文写于 DEC-12 之前，其中的 `Chunks`/`SourceChunks`
> domain 已被词表收敛取代：`Chunks` 删除（读作 `ResultChunks`），`SourceChunks` 暂缓（0 使用）；
> GS 循环 domain 先由 `Groups` 定名为 `CarrierParts`（DEC-12），后改名为 `GSChunks`（DEC-14，语义与
> 按需状态不变，`CarrierParts` 仅作历史名）。本文正文相应处一律读作 `GSChunks`；以 `decisions.json` 的
> `DEC-12-CONVERGENCE` / `DEC-14-GS-DOMAIN-NAME` 与 `representation-spec.md` §1.4 为准。
>
> **后续批准（DEC-13 / DEC-15 / DEC-16 / DEC-17，owner=user）**：GSChunks 已解禁进入闭集（DEC-15），
> 七条单骨架 GS 规则现为 dag witness，故本文 §2 的 C1 行“GSChunks red `E_DOMAIN_ON_DEMAND`”与 §3
> 的 DEC-12 admission 案例已被取代；DEC-17 将为 `[VMI-RE]` step 补 `slots`/`numGroups`/operand id，
> 落地后 C5/C7/C8 的“partial”状态也会收窄。以 `decisions.json` 与 `representation-spec.md` 为准。

## 1. Checker entry points

    tools/vmi-rulegen/vmi-rulegen --check-declared-emitted
    tools/vmi-rulegen/vmi-rulegen --check-emitfunc-approval
    tools/vmi-rulegen/vmi-rulegen --scan-form-a

Source: vmi_rulegen/form_a.py (model, parser, evaluator, C0-C9) and
vmi_rulegen/form_a_scan.py (synthesis and the requirement mapping). Data:

    data/process/form-a-declarations.json          compliant emitExpr witnesses (list 1)
    data/process/form-a-emitfunc-proposals.json    pending emitFunc proposals (list 2), approval=pending
    data/process/form-a-scan.json                  the full rule/requirement scan with reasons

A declaration record is exactly one of emitExpr (a text form-A program) or
emitFunc + funcReason. The checker reads approvedEmitFuncs only from
decisions.json; the proposals file is never treated as approval.

## 2. C0-C9 implementation coverage

| # | check | implemented | how far it is judged |
|---|---|---|---|
| C0 | emit-form-and-leaf-vocabulary | yes | exactly-one-of; non-empty funcReason; procedure registration; leaf in the closed vocabulary (trace-observed ops + Pset, DEC-12); Vpack/Vsts red `E_LEAF_ON_DEMAND` |
| C1 | domain-admissibility | yes | ResultChunks allowed; SourceChunks/GSChunks red `E_DOMAIN_ON_DEMAND`; deleted Chunks red `E_DOMAIN_UNKNOWN`; Groups/Slots red `E_STRUCTURAL_FOREACH`; static domains red |
| C2 | view-part-set | yes | per result group; `part 集 == View(layout, ratio, lane-stride)` (spec 1.5); a part-less Vcvt is UNIT; a folding group also needs `#Vcvt == #parts` |
| C3 | merge-arity | yes | folding groups only (`#Vor > 0`): `#Vor == #parts - 1`; un-merged widening is not a fold |
| C4 | stepcount-formula | yes | const + coefficient*domain over the observed bindings only |
| C5 | mask-binding-scope | partial | checked inside the declaration; the trace has no operand ids |
| C6 | value-resolution | yes | declaration-internal def-before-use and index scoping |
| C7 | trace-skeleton | partial | (op, part) skeleton and order; operand identity and the Vor folding tree are not observable |
| C8 | instance-presence | partial | checked against the union of observed paths; unobserved bindings are not judged |
| C9 | emit-func-approval | yes | separate entry; reports approved names and every unapproved/unknown use |

Checker-added diagnostics outside the spec table: E_FOREACH_CARDINALITY (a
second or nested ForEach) and E_RULE_UNKNOWN (a declaration naming no
inventory rule). The four unjudgeable classes above are reported in the metrics
field unjudgedChecks and are exactly the spec 3.5 limitations: no operand ids
in [VMI-RE], no folding-tree shape, no unobserved binding, no semantic or
hardware validity.

## 3. Test results

* python3 -m unittest tools.vmi-rulegen.tests.test_form_a: 68 tests, all pass.
  Positives: the two spec samples pass end to end; the parser, the symbolic
  step count and the (layout, ratio, lane-stride) view table; the eleven
  hand-written part-view witnesses reconcile with their [VMI-RE] traces and
  their declared views equal the observed Vcvt part sets. Negatives (each
  asserts the matching failure name): tampered arity, a tampered lane-stride
  part, structural/static/unknown domain, unknown leaf, bad Pset bits, free
  value, non-Pset mask, part-view mismatch, a second ForEach, wrong trace,
  changed step count, missing instance, plus every emitFunc case (unapproved,
  approved, missing reason, unknown, boundary mismatch, exactly-one-of
  both/neither) and the two CheckResult entries. DEC-12 admission cases:
  closed BINDING_DOMAINS == {ResultChunks}; SourceChunks/GSChunks red
  E_DOMAIN_ON_DEMAND; deleted Chunks red E_DOMAIN_UNKNOWN; Vpack/Vsts red
  E_LEAF_ON_DEMAND and absent from the closed set; Vdup kind listed unverified.
* Full suite python3 -m unittest discover -s tools/vmi-rulegen/tests: 186
  tests, 2 failures in tests/test_emission_inventory.py
  (test_declared_emit_is_extracted, test_executable_rules_have_anchors, both
  sourceAnchor empty from a live llvm-tblgen re-extraction). They reproduce at
  the base commit with this change stashed, so they are pre-existing and
  environmental, not caused here.
* Shipped declarations pass: --check-declared-emitted, exit 0, 31/31 ok.
* Pending proposals are red by design: --check-emitfunc-approval
  --emit-declarations form-a-emitfunc-proposals.json, exit 1, 57 names / 69
  rules E_EMITFUNC_UNAPPROVED.

## 4. List 1: dag-expressible

29 of 191 TD rules (all executable cast; none memory), and 57 of 360
requirements (46 guard branches of those rules plus 11 RULE items):

| rule | op | derived stepCount | arity |
|---|---|---|---|
| R_BC_EQWIDTH | pto.vmi.bitcast | 0 + ResultChunks | [] |
| R_BC_WIDENING_C | pto.vmi.bitcast | 0 + ResultChunks | [] |
| R_FS_16_32_LS2_C | pto.vmi.fptosi | 1 + ResultChunks | [0] |
| R_FS_16_8_C_LS2 | pto.vmi.fptosi | 1 + ResultChunks | [0] |
| R_FS_32_16_C_LS2 | pto.vmi.fptosi | 1 + ResultChunks | [0] |
| R_FU_16_8_C_LS2 | pto.vmi.fptoui | 1 + ResultChunks | [0] |
| R_SF_32_32_SAME | pto.vmi.sitofp | 1 + ResultChunks | [0] |
| R_TF_16_16_CC | pto.vmi.truncf | 1 + ResultChunks | [0] |
| R_TF_32_16_C_LS2 | pto.vmi.truncf | 1 + ResultChunks | [0] |
| R_TF_32_16_D2_C | pto.vmi.truncf | 1 + 4*ResultChunks | [1] |
| R_TF_32_8_C_LS4 | pto.vmi.truncf | 1 + ResultChunks | [0] |
| R_TF_32_8_D2_LS2 | pto.vmi.truncf | 1 + 4*ResultChunks | [1] |
| R_TF_32_8_D4_C | pto.vmi.truncf | 2 + 7*ResultChunks | [3] |
| R_TF_BF16X2_F4_C_LS4 | pto.vmi.truncf | 1 + 2*ResultChunks | [0] |
| R_TF_BF16X2_F4_D2_LS2 | pto.vmi.truncf | 1 + 6*ResultChunks | [1] |
| R_TF_BF16X2_F4_D4_C | pto.vmi.truncf | 1 + 12*ResultChunks | [3] |
| R_TI_32_16_D2_C | pto.vmi.trunci | 2 + 3*ResultChunks | [1] |
| R_TI_32_8_D2_LS2 | pto.vmi.trunci | 2 + 3*ResultChunks | [1] |
| R_XF_16_32_LS2_C | pto.vmi.extf | 1 + ResultChunks | [0] |
| R_XF_8_32_C_D4 | pto.vmi.extf | 1 + 4*ResultChunks | [0] |
| R_XF_8_32_LS2_D2 | pto.vmi.extf | 1 + 2*ResultChunks | [0] |
| R_XF_8_32_LS4_C | pto.vmi.extf | 1 + ResultChunks | [0] |
| R_XF_8_32_LS4_C_F4 | pto.vmi.extf | 1 + 2*ResultChunks | [0] |
| R_XI_16_32_D2_D4 | pto.vmi.extsi | 1 + 4*ResultChunks | [0] |
| R_XI_16_32_LS2_C | pto.vmi.extsi | 1 + ResultChunks | [0] |
| R_XI_8_32_C_D4 | pto.vmi.extsi | 1 + 4*ResultChunks | [0] |
| R_XU_16_32_LS2_C | pto.vmi.extui | 1 + ResultChunks | [0] |
| R_XU_8_16_LS2_C | pto.vmi.extui | 1 + ResultChunks | [0] |
| R_XU_8_32_LS4_C | pto.vmi.extui | 1 + ResultChunks | [0] |

Each witness passes C0-C9 against all observed paths and is stored in
form-a-declarations.json. Example witness (R_TF_32_8_D4_C, condensed):

    let %ms = Pset(bits=32);
    ForEach<ResultChunks, %c> {
      let %mr = Pset(bits=8);
      let %p0 = Vcvt(part=P0, src=%src[%c], mask=%ms);
      let %p1 = Vcvt(part=P1, src=%src[%c], mask=%ms);
      let %p2 = Vcvt(part=P2, src=%src[%c], mask=%ms);
      let %p3 = Vcvt(part=P3, src=%src[%c], mask=%ms);
      ... three Vor leaves fold the four partials ...
    }

Method note (honest): the scan synthesizes a witness from (cell, trace) and
then runs the checks; it does not invent unobserved variants. The derived
properties C2/C3 and the cross-path C7/C8 are real tests, but a rule whose only
path fixes the loop size can pass with a formula that no other binding confirms
(spec 3.5 item 6).

## 5. List 2: cannot write (spec 1.8 reports)

162 of 191 rules (93 cast + 69 memory) and 303 of 360 requirements. Merged
reason histogram over both lists (non-dag units, 465 total):

| reason | rules | requirements | merged | first fix |
|---|---|---|---|---|
| no-trace | 71 | 134 | 205 | add lit tests / probes (B4 prerequisite) |
| structural-procedure | 69 | 44 | 113 | user-approved emitFunc, or address/mask vocabulary |
| structural-layout | 14 | 60 | 74 | group-slot vocabulary extension |
| variant-split | 1 | 34 | 35 | split the def per variant |
| no-symbolic-skeleton | 6 | 17 | 23 | rule split (part-major ordering) |
| diagnostic | 0 | 11 | 11 | no emission; rule/emitter layer only |
| wildcard-layout | 1 | 3 | 4 | concretize AnyLayout/SameAsSrc |

Four-part examples (rule id / cell / why / options; all recorded in
form-a-scan.json):

    rule id : R_GSLOT_GS
    cell    : op=group_slot_load, resultLayout=gs*
    why     : the procedure materializes addresses/masks per group/slot; outside the closed grammar
    options : (a) approve emitFunc "GroupSlotLoad" (cost: procedure body is not reconcilable)
              (b) extend the vocabulary with the address/mask domain and arithmetic
                  (cost: new ISA semantics evidence)
    recommend: user decision; the author does not approve

    rule id : R_TI_16_8_C_LS2
    cell    : op=pto.vmi.trunci, src=c(), dst=ls(2), 16->8, ShCastLS2
    why     : the trace splits on saturate == NOSAT: a bitcast-only carrier
              path (no Vcvt) and a pset_b16 + EVEN lane path; one fixed-period
              ForEach cannot cover both skeletons
    options : (a) split the rule per saturate variant (cost: rule count grows)
              (b) approve an emitFunc (cost: procedure body is not reconcilable)

    rule id : R_XF_16_32_C_D2
    cell    : op=pto.vmi.extf, src=c(), dst=d(2), 16->32
    why     : the trace is part-major (EVEN^n then ODD^n); a single ForEach over
              chunks would be chunk-major, so no prefix+body skeleton fits
    options : (a) split the rule so each skeleton is separately expressible
              (b) approve an emitFunc

    rule id : R_TF_BF16_F32_CC
    cell    : op=pto.vmi.truncf, src=c(), dst=c(), 32->16, variant=preferred
    why     : two observed variants (strict_or_sat, fastmath_z_nosat) have
              different skeletons; form A wants one rule per variant
    options : (a) split the def per variant, rebinding the shared signature
              (b) approve an emitFunc only if the variants cannot be named

    rule id : R_FPI_WIDEN_DENSE (representative of 71 no-trace cast rules)
    cell    : op=pto.vmi.fptosi, src=any, dst=sameAsSrc, 16->32
    why     : no [VMI-RE] path reaches the rule, so C7/C8 cannot be judged
    options : (a) add a lit test that binds the variant (cost: test authoring)
              (b) probe the emitter for a synthetic binding (cost: emitter-side probe)

## 6. Next steps, cheapest first

1. Vocabulary-first (spec 1.3/1.4 extension, then re-scan): the group-slot
   domain/view is the cleanest vocab target and would move 74 units
   (14 cast rules + 60 requirements) from structural-layout to dag. The memory
   address/mask family (113 units) is the second candidate, but the spec treats
   it as the natural emitFunc case, so user approval is the shorter path.
2. Rule split for the remaining structural gaps: no-symbolic-skeleton (23
   units; part-major ordering or a saturate-dispatched carrier/lane split) and
   variant-split (35 units). Wildcard concretization is small (4 units:
   R_FPI_SAMEWIDTH plus its requirements).
3. No-trace is the largest single block (205 units) but is measurement work,
   not representation work: add lit tests/probes before declaring those rules.
4. The view-closure work is done: part-view (25), part-count (10) and arity (6)
   no longer appear after spec 1.5 names the ratio x lane-stride subsets and
   C2/C3 are scoped to folding groups.

## 7. emitFunc approval

approvedEmitFuncs in decisions.json is empty and stays empty. The scan
proposed 57 distinct procedure names across the 69 memory rules and wrote them to
form-a-emitfunc-proposals.json with approval=pending; the checker reports every
one as E_EMITFUNC_UNAPPROVED. No name is approved without the user.

## 8. Reproduce

    tools/vmi-rulegen/vmi-rulegen --scan-form-a
    tools/vmi-rulegen/vmi-rulegen --check-declared-emitted
    tools/vmi-rulegen/vmi-rulegen --check-emitfunc-approval
    tools/vmi-rulegen/vmi-rulegen --check-emitfunc-approval \
      --emit-declarations tools/vmi-rulegen/data/process/form-a-emitfunc-proposals.json
    python3 -m unittest discover -s tools/vmi-rulegen/tests
