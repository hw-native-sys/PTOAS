<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# S4 step 2: explicit result naming (%out[<index>]) and its invariants

Status: **landed; the legacy evalEmit path is still authoritative**.  Authority:
[emit-expr-correctness-model.md](emit-expr-correctness-model.md) sections 2-3
and the user's decided wording: results are always explicit, the reserved name
`%out` carries an index expression, and the loop cardinality is bindable.
The default `vmi-rule-emit=drive` path, every generated artifact other than the
two emit-step tables, and the predicate semantics are unchanged.

## 1. Syntax and the single parser

- A result is bound explicitly: `let %out[<index>] = <leaf>(...);`.
- The index is an additive expression over a constant, a bound loop index, the
  ForEach cardinality binding `%n`, or `Size(domain)`.  Nothing else parses.
- The cardinality binding is the optional third ForEach element:
  `ForEach<SourceChunks, %c, %n>` binds `%n = Size(SourceChunks)`; the same
  value can always be written `Size(SourceChunks)` inline.
- `%out` is a reserved namespace: an ordinary let may not be named `%out`, only
  `%out[...]` may be used, and `%out` may not appear as an operand.
- A VReg value that is neither consumed nor bound to `%out[...]` is
  `E_DEAD_VALUE`; a mask-view `Vbitcast` is a materialisation, not a result,
  and is exempt.
- One parser: `tools/pto-tblgen/VMIRuleEmitStepsEmitter.cpp` renders
  `slot=<expr>` and `card=<name>` into the canonical table; the shadow
  interpreter and `form_a.parse_emit_steps` consume that table.

## 2. Invariants and failure names

| invariant | implementation | failures |
|---|---|---|
| B4 slot bijection onto `{0..N-1}` | `vmiRuleStepInterpret` (C++), `_check_slots` (Python) | `E_SLOT_BIJECTION`, `E_SLOT_DUPLICATE`, `E_SLOT_OUT_OF_RANGE` |
| B5 slot type/kind | same | `E_SLOT_TYPE` |
| B8 step-count formula | `vmiRuleStepInterpret` (against `formula const/coeff`), `_solve` | `E_STEPCOUNT_FORMULA` |
| B9 domain cardinality | `vmiRuleStepDomainSize` (C++), `BINDING_DOMAINS`/unroll (Python) | `E_DOMAIN_CARDINALITY` |

B9 is the closed form `ResultChunks=|resultTypes|`,
`GSChunks=SourceChunks=|sourceParts|`.  The C++ `min(sourceParts, resultTypes)`
and the Python `_solve` 0..64 fit are removed; `SourceChunks` is admitted with
`R_XI_16_32_D2_D4` (and the packed-widen factor family) as its existence
reason.  Reconciling a migrated declaration follows B13: the `(op, part)`
multiset, the slot bijection and the step-count formula are compared, not the
emitted schedule.

## 3. Migration

61 declarations migrated: the 57 TD `emitExpr` plus the 4 tool-only wildcard
defs.  44 single-sink rules take `%out[%c]`/`%out[%p]`; the multi-result rules
take explicit constant or `%n + %c` indices.  Four rules move from
`ResultChunks` to `SourceChunks` because their executor loops the source side
(`R_XI_16_32_D2_D4`, `R_XF_8_32_C_D4`, `R_XI_8_32_C_D4`, `R_XF_8_32_LS2_D2`);
`R_XI_16_32_D2_D4` uses the part-major `%out[%c]` / `%out[%n + %c]` pair.  The
two BF16x2 narrowing declarations are restructured to a faithful single-sink
dataflow (the old skeleton had several unconsumed VRegs).  No rule needed a
spec 1.8 stop-report and no `emitFunc` was approved.

## 4. Verification

- Shadow double-run `vmi-rule-emit=steps` over the 1250 `.pto` files of
  `test/lit/vmi_new` + `test/lit/vpto`: **57 checked, 57 OK, 0 mismatch**
  (the single pre-existing `R_XI_16_32_D2_D4` divergence is closed).
- 33 non-step `.gen.inc` byte-identical to the pre-change build; only
  `VMIEmitSteps.gen.inc` and `VMIEmitStepsText.gen.inc` differ.
- lit 2016 discovered / 53 failures, name-for-name identical to
  `/tmp/base_fails.txt`; `--check-emit-steps` 57/57,
  `--check-declared-emitted` 61/61,
  `--check-candidates` 144/0/1063/0, `--scan-form-a` 208/61/147 + 311/80/231,
  `--check-predicates` 9/9/0/0, `--check-td-legality` 313/313 + 45/45,
  `--check-classification` 4619/4619, unit tests 210 + the 2 pre-existing
  `test_emission_inventory` failures.

## 5. Honest remaining gaps

- Slot to `(part, sourceChunk)` mapping (`SlotView`) is still not compared:
  B13 makes the reconciliation order-insensitive, so a pure permutation of the
  declared slots is not independently observable.
- Operand identity, the Vor folding tree and `Vdup.kind` stay unobservable
  until the trace carries operand ids (correctness model section 3.5).
- A declaration with no `%out` at all still parses for synthetic fixtures
  (the checker only arms the dead-value rule once a declaration uses slots);
  every product declaration is migrated, so the build-time TD path is strict.
