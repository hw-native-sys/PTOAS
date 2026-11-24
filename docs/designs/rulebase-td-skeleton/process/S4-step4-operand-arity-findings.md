<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# B11: form-A operand arity, roles and value resolution

Status: **landed; the legacy `evalEmit` path is still authoritative**.  Authority:
[emit-expr-correctness-model.md](emit-expr-correctness-model.md) 3.1 B11 and the leaf signature
table in 2.2.  The default `vmi-rule-emit=drive` path, the predicate semantics and every
generated artifact other than the two emit-step tables are unchanged.

## 1. What B11 checks, and what each failure catches

`vmi_rulegen/form_a.py` gains `OPERAND_SIGNATURES`, `VALUE_ROLES`, `_match_operands`,
`_value_resolves` and `_check_operands`; `_scope_block` calls `_check_operands` for every leaf.
The accepted layouts are grounded in the authoritative step-role set of
`VMIRuleEmitter.cpp`'s builders (`vmiRuleVdupStep` {Zero,Mask} :300-305, `vmiRuleVcvtStep`
{Src0,Mask} :307-314, `vmiRuleBitcastStep` {Src0} :316-322, `vmiRuleVintlvStep`
{Zero,Src0}/{Src0,Src1} :324-337, `vmiRuleVdintlvStep` {Src0,Zero}/{Src0,Src1} :339-352,
`vmiRuleVorStep` {Src0,Src1,Mask} :354-361, `vmiRuleZunpackStep`/`vmiRuleSunpackStep` {Src0}
:365-381) and the model's 2.2 table.

| failure | catches | example |
|---|---|---|
| `E_OPERAND_MISSING` | a required role is absent | `Vbitcast()`, `Vzunpack()`, `Vcvt(src=..)` without mask |
| `E_OPERAND_ARITY` | too many operands, or a repeated role | `Vbitcast(%a, %b)`, `Vcvt(src=.., src=..)` |
| `E_OPERAND_ROLE` | an operand name that is not a role or parameter of the leaf | `Vbitcast(source=%a)` |
| `E_VALUE_UNRESOLVED` | a value-role operand that is a literal or an unresolvable reference | `Vbitcast(5)`, `Vbitcast(%nope)` |

`E_VALUE_UNRESOLVED` is reported next to the existing C6 `E_FREE_VALUE`: C6 owns the
scope/binding contract for every value, B11 owns the operand-role contract (`src`/`src0`/`src1`/
`mask` must be a reference, not a literal).  Operand identity (which value the emitted op
consumes) stays unverified because `[VMI-RE]` steps carry no operand id.

One deliberate extension beyond the 2.2 table: the model lists `Vintlv`/`Vdintlv` with
`src0`/`src1`, but the authoritative `vmiRuleVintlvStep`/`vmiRuleVdintlvStep` also carry the
zero-seeded variant {Zero,Src0}/{Src0,Zero}.  The notation writes the implicit Zero only when it
is a let value (`Vdup`'s seed), so a zero-seeded interleave declares one operand; B11 accepts
both arities.  This is an emitter fact, not a new role.

## 2. Defect inventory (8 of the 61 declarations, 8 missing source operands)

Every `src` was dropped by the scan synthesizer when the leaf had no earlier producer; the
emitter always passes a source, so all eight are the same one-operand hole.

| rule | leaf | declared before | declared after | authoritative evidence |
|---|---|---|---|---|
| `R_BC_EQWIDTH` | `Vbitcast` | `Vbitcast()` | `Vbitcast(%src[%c])` | `evalBitcast`:1648 `emitBitcast(loc, source, resultType)` over `bindings.sourceParts[index]`, kernel :3561 |
| `R_BC_WIDENING_C` | `Vbitcast` | `Vbitcast()` | `Vbitcast(%src[%c])` | same `evalBitcast` route |
| `R_TI_16_8_GS_CARRIER` | `Vbitcast` | `Vbitcast()` | `Vbitcast(%src[%p])` | `evalTruncIGroupSlot` NOSAT carrier route :2646-2660 `emitBitcast(source, resultType)` |
| `R_XU_8_16_GS_DENSE` | `Vzunpack` | `Vzunpack()` | `Vzunpack(%src[%p])` | `emitExtUIDenseGroupSlotPart`:2804-2819, source = `bindings.sourceParts` via `evalExtUIGroupSlot`:2964 |
| `R_XU_16_32_GS_DENSE` | `Vzunpack` | `Vzunpack()` | `Vzunpack(%src[%p])` | same |
| `R_XU_8_32_GS_DENSE` | `Vzunpack` | `let %v1 = Vzunpack()` | `let %v1 = Vzunpack(%src[%p])` | same, ratio-4 chain: first unpack reads the source |
| `R_XI_16_32_GS_DENSE` | `Vsunpack` | `Vsunpack()` | `Vsunpack(%src[%p])` | `emitExtSIDenseGroupSlotPart`:3082-3099 via `evalExtSIGroupSlot` |
| `R_XI_8_32_GS_DENSE` | `Vsunpack` | `let %v1 = Vsunpack()` | `let %v1 = Vsunpack(%src[%p])` | same, ratio-4 chain |

No declaration had too many operands or a wrong role name, and no item needed a signature
extension beyond the zero-seeded interleave note above, so there is no 1.8 stop-report.

## 3. Fixes

- `vmi_rulegen/form_a_scan.py`: `_render_block` records `%src[<loop index>]` for a
  source-consuming leaf with no earlier producer (`SOURCE_PSEUDO_LEAVES`), the root cause of the
  missing operands.
- `data/process/form-a-scan.json` regenerated and `data/process/form-a-declarations.json`
  patched with the same eight operands.
- `lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td`: the seven migrated declarations
  (`R_BC_WIDENING_C`, `R_TI_16_8_GS_CARRIER` and the five dense unpack rules) fixed;
  `R_BC_EQWIDTH` is tool-only and has no TD `emitExpr`.

## 4. Verification

- Shadow double-run `vmi-rule-emit=steps` over the 1250 `.pto` files of `test/lit/vmi_new` +
  `test/lit/vpto`: **57 checked, 57 OK, 0 mismatch**.
- `--check-golden` 61/61; `--check-emit-steps` reconciled 57/57; `--check-declared-emitted`
  61/61 (`ok=61`, `approvedEmitFuncs=[]`).
- 35 `.gen.inc`: 33 byte-identical; only `VMIEmitSteps.gen.inc` and `VMIEmitStepsText.gen.inc`
  differ (the two step tables).
- lit: 2016 discovered / 53 failed, name-for-name identical to `/tmp/base_fails.txt`.
- unit tests: 230 (222 + 8 new B11 cases), only the 2 pre-existing `test_emission_inventory`
  failures.
- `--scan-form-a` 208/61/147 and 311/80/231; `--check-predicates` 9/9/0/0;
  `--check-candidates` 144/0/1063/0; `--check-td-legality` 313/313 + 45/45;
  `--check-classification` 4619/4619.  Rule ids and variant ids are unchanged.

## 5. Honest remaining gaps

- Operand identity stays unverified: `[VMI-RE]` steps still carry no operand ids, so B11 checks
  the declaration against itself and the emitter signature, not the emitted SSA edges.
- The 2.2 `Vintlv`/`Vdintlv` row is refined by the emitter's zero-seeded arity (section 1); a
  future trace field could make the choice explicit.
- `Vdup.kind` and the `Vor` folding tree remain unobservable.
