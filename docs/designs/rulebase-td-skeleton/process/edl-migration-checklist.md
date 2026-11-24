<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# EDL migration and legacy-emission deletion checklist

> Companion to the frozen
> [edl-language-spec.md](edl-language-spec.md) and to
> [extensible-emission-architecture.md](extensible-emission-architecture.md) sections 6-7.
> Every batch is one commit, keeps the default product behavior unchanged
> until the migration completes, and leaves the repository green.

## 0. Rules that hold for every batch

1. **No silent fallback.** A body that cannot be expressed in EDL is reported
   (rule id, cell, reason, options, recommendation); it is never rewritten to
   the legacy path silently and never rewritten to a `call` without a
   per-name approval and reason.
2. **Baseline invariance.** Before the migration completes the default must stay
   bit-identical: same lit failure set, same unit-test failures, and the 35
   `lib/PTO/Transforms/vmi-rule-tables/*.gen.inc` byte-identical except for a
   batch that states the necessary change.
3. **Verification per batch.** SSA isomorphism `(op, operands, types, slot)`
   on the moved rules, plus the lit/unit baseline.  A numeric or simulator
   oracle is required where it exists; where it does not, the gap is recorded
   and the batch must not claim numeric correctness.
4. **Compliance.** `enforce-ptoas-code-compliance` 0 error / 0 warning on the
   changed code.

## 1. Batch plan

| # | batch | scope | exit condition |
|---|---|---|---|
| B0 | evidence freeze | EDL spec + this checklist | documents frozen; no product change |
| B1 | framework | C++ fixed interpreter + primitive registry replacing the `driveSteps` per-leaf chain, same 25 rules | byte-identical gen.inc; lit unchanged; `vmi-rule-emit=shadow` reconciles 0 mismatches |
| B2 | registry data | move the 25-rule C++ whitelist to a data field (`emitForm` or equivalent) | table order generated; no C++ rule list remains |
| B3+ | rule families | migrate the blocked families one at a time: mask pattern, view/packed, unpack, interleave, source-index | per family: isomorphism + byte diff; then flip that family to `interpreted` |
| Bn | finish | delete the legacy path (section 2) once every rule is `interpreted` or explicitly escaped | no legacy symbol remains (section 2 grep evidence) |

## 2. Deletion checklist (execute only when the migration is complete)

Each item is deleted only after its replacement is authoritative and its rules
are verified.  The grep commands are the acceptance evidence; all must return
no match.

### 2.1 Rule-id dispatch and `eval*` orchestrators

| symbol | current anchor | replacement |
|---|---|---|
| `VMIRuleEmitter::evalEmit` | `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` (the `id == ...` chain) | fixed interpreter + registry |
| every `eval*` procedure called by `evalEmit` | same file | registry builder strategies / rule data |
| the `isStepTableDrivenRule` C++ whitelist | `VMIRuleEmitter.cpp:3305` | data `emitForm` field (B2) |
| `isStepLeafSupported` | `VMIRuleEmitter.cpp:3333` | primitive registry lookup |
| the per-leaf `if` chain in `driveSteps` | `VMIRuleEmitter.cpp:3359-3551` | generic emit loop + registry |
| `resolveResultType` / `resolveOperand` special cases | `VMIRuleEmitter.cpp:3391,3420` | `type=` / type rule + additive index expr |
| `vmiRuleStepMaskVRegType` width special case | `VMIRuleEmitter.cpp:3339` | `mask_bits` type rule + type table |

Acceptance greps (all empty after deletion):

~~~bash
grep -rn 'evalEmit' lib/PTO/Transforms/VMIToVPTO/
grep -rn 'isStepTableDrivenRule\|isStepLeafSupported' lib/
grep -rn 'vmiRuleStepMaskVRegType' lib/
~~~

### 2.2 Legacy rule-table bypass and dead carriers

- `VMIRuleTableEntry` bypass record (`lib/PTO/Transforms/VMI/rules/VMICommon.td`,
  "these records are a bypass") — removed once every executable row is a
  `VMIEmitRule`.
- Retired step-table/declaration carriers that the fixed interpreter replaces
  (`VMIRuleStepDecl` field-by-field leaf schema, the `isStepLeafSupported`
  vocabulary, the legacy `min()` domain binding in the shadow path,
  `VMIRuleStepInterpreter.cpp`).

Acceptance greps:

~~~bash
grep -rn 'VMIRuleTableEntry' lib/ tools/ include/
grep -rn 'isStepLeafSupported\|legacy min()\|retired fit' lib/ tools/
~~~

### 2.3 Documentation and tools

- legacy release snapshots are out of scope (manual-authoring boundary), but
  the current high-level manuals must not name the removed legacy ops.
- `tools/vmi-rulegen` projections that read the removed fields must be updated
  in the same change.

### 2.4 Census at B1 (what still has to go)

Measured on the authority tree at the B1 commit:

| item | count | command |
|---|---:|---|
| `evalEmit` references | 13 | `grep -rn 'evalEmit' lib/PTO/Transforms/VMIToVPTO/ \| wc -l` |
| `VMIRuleEmitter::eval*` procedure definitions | 34 | `grep -cE '^FailureOr<VMIRuleEmitPlan> VMIRuleEmitter::eval[A-Za-z]+' lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` |
| `isStepTableDrivenRule` sites | 2 (definition + one use) | `grep -rn 'isStepTableDrivenRule' lib/` |
| drive whitelist rules | 25 | the `kRules[]` initializer |
| `VMIEmitRule` records | 144 | `grep -c '^def R_' lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td` |
| rules with an `emitExpr` declaration | 61 | `grep -c 'emitExpr = ' ...` |

So the deletion is not a small cleanup: 34 legacy procedures and 13 call sites
remain, and 83 of the rules have no declaration yet.  The registry (B1) covers
the drive path of the 25 whitelisted rules; the data-driven selection field
(B2) and the per-family declaration work (B3+) come first.


## 3. E1/E2/E3 metric (measured on the product, per batch)

The extensibility claim is "new cost", measured as real changed lines:

| experiment | allowed change | measured changed lines |
|---|---|---|
| E1 add one same-shape rule | rule data only | TBD (product) |
| E2 add one type | type table + type system only | TBD (product) |
| E3 add one ISA op | exactly one primitive registration | TBD (product) |

The spike's independent measurement is in
[spike-extensible/report.md](../spike-extensible/report.md) section 7
(E1 +10, E2 +2, E3 +5 lines, framework digest stable).

## 4. Numeric / simulator oracle status

- Migration-time strong oracle: the legacy path's output (shadow byte diff).
- Post-flip oracle: B-class static invariants + golden + lit + CA-model sampling
  (mask widths 8/16/32; ratio 2/4; lane-stride 1/2/4; part-major).
- **Gap**: CA-harness reuse and the required vector count are not yet
  established.  A batch without a numeric oracle records the gap and does not
  claim numeric correctness.

## 5. Realized batches (progress log)

### B0 - evidence freeze (committed)

`edl-language-spec.md` (frozen v1.0) and this checklist.  No product change.

### B1 - product fixed interpreter + primitive registry (committed)

- New `lib/PTO/Transforms/VMIToVPTO/VMIPrimitiveRegistry.cpp`: one record per
  leaf (Pset, Vcvt, Vbitcast, Vor, plus the registered-but-not-yet-driveable
  Vdup/Vintlv/Vdintlv/Vzunpack/Vsunpack), each carrying the operand signature
  (name, role, canonical step-table field), the closed construction strategy,
  the result-type rule, the result count and the emitted op.
- `VMIRuleEmitter::driveSteps` no longer branches on a leaf name: it looks the
  primitive up, resolves operands positionally from the registry signature, and
  dispatches on the closed `VMIPrimitiveBuilder` set.  The retired
  `isStepLeafSupported` vocabulary check is replaced by the registry lookup
  (unregistered or strategy-less => loud failure, no fallback).
- `vmiRuleStepDeclaredOp`/`vmiRuleStepIsResultOp` are single-sourced through
  the registry, so the build-time table, the reconciliation and the drive path
  cannot drift.
- Measured: 35/35 `vmi-rule-tables/*.gen.inc` md5 byte-identical; lit
  2016 discovered / 1962 passed / 53 failed with a failure-name set identical to
  the recorded baseline; unit tests 234 passed / 2 pre-existing
  `test_emission_inventory` failures; compliance 0 error / 0 warning.
- Not in B1 (deferred): `type=` and `pattern=` are not yet in the canonical
  table schema, so the interpreter keeps the existing slot/Vor-chain type
  resolution and the all-true Pset; the registry type-rule field is consulted
  only as a last resort (`same_as_src`).  Those are the B3 family batches.

### B1.5 - ODS auto-derivation feasibility (committed separately)

`ods-primitive-derivation-feasibility.md`: feasible with the stock MLIR
`MLIRTableGen` target and `MLIR_INCLUDE_DIRS`; measured by parsing
`PTOOps.td` with `mlir-tblgen --gen-op-defs` (exit 0, 192712 lines).  The
backend is the remaining step, not a toolchain gap.

### B2 - data-driven emitForm (committed)

- `VMIEmitForm` closed set (legacy|interpreted) and `VMIEmitRule.emitForm` in
  `VMICommon.td`; the 25 migrated rules marked `EF_Interpreted`; rendered into
  `VMIRuleTable.gen.inc`; `VMIRuleEmitter::run` reads `VMIRuleDecl.emitForm` and
  the C++ allow list (`isStepTableDrivenRule`) is deleted.
- Among the 35 generated tables only `VMIRuleTable.gen.inc` changes.  lit
  1962/53 identical failure set; unit 234/2 pre-existing; compliance 0/0.

### B2.5 - EDL v1.1 re-scoping (committed)

`edl-language-spec.md` v1.1: only ISA facts enter the language (Pset `pattern`,
unpack `part`, multi-result interleave); intermediate views/types, the zero
vector, emission order and source-index arithmetic are derivation / primitive /
acceptance.  The `type=` clause and the `Prefix(...)` pattern form are removed;
result types are derived.

### B3a - Pset pattern schema (committed)

- The build-time parser validates a Pset `pattern=` token from the closed ISA
  set {PAT_ALL, PAT_ALLF, PAT_VL{1,2,3,4,8,16,32,64,128}}; the canonical table
  carries `pattern=id:<token>`; the runtime leaf parses it; the drive Pset
  branch emits an all-true mask for an absent / `PAT_ALL` token and
  `emitPatternMask` otherwise, and records the token in the plan step.
- Default unchanged: the 35 tables are byte-identical to B2; lit baseline
  unchanged.
- **Decision needed (section 1.8)**: the group-slot mask family derives its
  pattern from the *bound layout*, not from a static rule fact.
  `R_TF_32_16_GS` (anchor `GS<8,8>`, canonical key `gs*`) serves both
  `slots=1` and `slots=8`; the legacy path picks `PAT_VL1` vs `PAT_VL8`
  from `layout.getSlots()`.  Experiment: flipping `R_TF_32_16_GS` to
  `interpreted` with `pattern=PAT_VL8` breaks
  `vmi_new/vmi_to_vpto_group_slot_truncf_slots1.pto` (expects
  `pto.pset_b32 "PAT_VL1"`); reverted.  The body cannot name a token that
  depends on the binding.  Options: (a) split the rule with a layout predicate
  and give each a static token (selection layer, design section 5), or (b) let
  the interpreter derive the prefix token from the bound layout when
  `pattern=` is absent (derivation layer).  Neither is decided here.
