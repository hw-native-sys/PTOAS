<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# S4 step 5: the Vdup zero vector and the interleave source operands

Status: **landed; the legacy `evalEmit` path is still authoritative**.  Authority:
[emit-expr-correctness-model.md](emit-expr-correctness-model.md) 3.1 B11, the leaf
signature table in 2.2, and the four `VMIRuleEmitter.cpp` step builders.  The
default `vmi-rule-emit=drive` path, the predicate semantics and every generated
artifact other than the two emit-step tables are unchanged.

## 1. Defect inventory (4 leaf instances over 2 rules)

The 57 TD declarations carry `Vdup` × 2, `Vintlv` × 1 and `Vdintlv` × 1.
Before this batch both rules wrote the zero vector as the single operand of the
interleave and left the loop-bound source implicit; B11 accepted that
one-operand form, so the missing source was an undocumented convention.

| rule | leaf(ves) | declared before | declared after |
|---|---|---|---|
| `R_XF_BF16_F32_GS` | `Vdup`, `Vintlv` | `Vdup(%v1)`, `Vintlv(%v2)` | `Vdup(0, %v1)`, `Vintlv(%v2, %src[%p])` |
| `R_TF_BF16_F32_GS_REDUCE` | `Vdup`, `Vdintlv` | `Vdup(%v1)`, `Vbitcast(%v2)`, `Vdintlv(%v3)` | `Vdup(0, %v1)`, `Vbitcast(%src[%p])`, `Vdintlv(%v3, %v2)` |

Emitter evidence:

- `vmiRuleVdupStep`: roles `{Zero, Mask}`, the zero a scalar seed
  (`appendVMIRuleZeroVectorSteps`:297-305).
- `R_XF_BF16_F32_GS` runs `evalBf16PairWidening`: `emitZeroVector` once at
  :1725-1729, the Pset+Vdup seed at :1731-1733, then per source part
  `create<VintlvOp>(*zero, sourcePart)` at :1739-1742 with
  `vmiRuleVintlvStep(..., lhsIsZero=true)` `{Zero, Src0}`.
- `R_TF_BF16_F32_GS_REDUCE` runs `evalGroupSlotBf16Reduce`: zero at
  :2333-2337, the seed at :2339-2341, then per carrier
  `Vbitcast(sourcePart)` at :2343-2348 and
  `create<VdintlvOp>(*carrier, *zero)` at :2349-2351 with
  `vmiRuleVdintlvStep(..., rhsIsZero=true)` `{Src0, Zero}`.

In both rules the zero vector is materialized once outside the loop; it is
referenced exactly once per emitted interleave.  No rule materializes its zero
inside the loop, so there is no stop-report.

## 2. Fixes

- `vmi_rulegen/form_a_scan.py`: `_render_block` emits `Vdup(0, <mask>)`, records
  the result as the zero vector, and renders the zero-seeded
  `Vintlv(zero, source)` / `Vdintlv(source, zero)`; a bitcast/unpack never
  consumes the zero vector and falls back to `%src[<index>]`.  The new
  `_prefix_reads_source` keeps every source-reading leaf out of the
  loop-invariant prefix, which moves the interleave and the carrier bitcast into
  the `ForEach` body.
- `lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td` and the two process JSONs:
  the two declarations above; the scan's requirement witnesses for
  `R_XF_BF16_F32_GS` follow (step-count formula `2 + 2*GSChunks`).
- `vmi_rulegen/form_a.py` (B11): the real signatures `Vdup {zero, mask}`,
  `Vintlv {zero, src0} / {src0, src1}`, `Vdintlv {src0, zero} / {src0, src1}`.
  The per-leaf `LEAF_VALUE_ROLES` keeps Vintlv/Vdintlv's zero a bound value while
  Vdup's zero is a scalar literal (`LEAF_CONSTANT_ROLES`).

## 3. B11 failures

| failure | catches | example |
|---|---|---|
| `E_OPERAND_MISSING` | a required role is absent, including the legacy one-operand interleave | `Vintlv(%z)`, `Vdintlv(%c)`, `Vdup(kind=ZERO)` |
| `E_OPERAND_ARITY` | too many operands or a repeated role | `Vintlv(%z, %s, %s)` |
| `E_OPERAND_ROLE` | an unknown operand name, or a reference where Vdup's scalar seed is required | `Vintlv(source=%s)`, `Vdup(%m, %m)` |
| `E_VALUE_UNRESOLVED` | a value-role operand that is a literal or an unresolvable reference | `Vintlv(%nope, %src[%p])` |

Positive and negative cases cover every leaf
(`tests/test_form_a.py::OperandSignatureTest`).  Operand identity (which value
each interleave consumes) stays unverified because `[VMI-RE]` steps carry no
operand id.

## 4. Verification

- Shadow double-run `vmi-rule-emit=steps` over the 1250 `.pto` files of
  `test/lit/vmi_new` + `test/lit/vpto`: **57 checked, 57 OK, 0 mismatch**.
- `--check-declared-emitted` 61/61; `--check-golden` 61/61 (113 frozen paths);
  `--check-emit-steps` reconciled 57/57 (`tableRules=57, tdRules=57`).
- 35 `.gen.inc`: 33 byte-identical; only `VMIEmitSteps.gen.inc` and
  `VMIEmitStepsText.gen.inc` differ (the two step tables).
- lit: 2016 discovered / 53 failed, name-for-name identical to
  `/tmp/base_fails.txt`.
- unit tests: 236 (230 + 6 new B11 cases); only the 2 pre-existing
  `test_emission_inventory` failures.
- `--scan-form-a` 208/61/147 and 311/80/231; `--check-predicates` 9/9/0/0;
  `--check-candidates` 144/0/1063/0; `--check-td-legality` 313/313 + 45/45;
  `--check-classification` 4619/4619; `approvedEmitFuncs` empty.  Rule ids and
  variant ids are unchanged (`VMIRuleTable.gen.inc` is byte-identical).

## 5. Honest remaining gaps

- Operand identity: a swapped `Vintlv(source, zero)` still passes because both
  roles resolve and `[VMI-RE]` steps carry no operand ids.
- The zero vector's loop placement is a declaration-shape fact, not a B11
  invariant: B11 accepts a zero materialized in the body as long as the roles
  resolve.
- `Vdup.kind`, the `Vor` folding tree and the result-slot `(part, source)`
  mapping remain unobservable.
