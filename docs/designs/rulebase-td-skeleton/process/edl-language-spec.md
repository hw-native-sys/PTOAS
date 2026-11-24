<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# EDL - Emission Data Language: frozen language and interpreter specification

> **Status: FROZEN v1.2.**  This document is the single source of truth for the
> EDL surface syntax and for the fixed interpreter that evaluates it.  It is
> normative.  v1.1 re-scopes the surface to **ISA-level facts only**: an item
> enters the language only when it is an ISA fact (Pset pattern, an unpack part
> operand, a multi-result interleave); intermediate views/types, the zero
> vector, emission order and source-index arithmetic are solved by derivation,
> the primitive registry, or the acceptance relation.  Any change to a normative clause requires a version bump
> (v1.1, v1.2, ...), a dated entry in section 12, and the corresponding change
> to the one build-time parser and the one product interpreter in the same
> change.  A change that only adds data (a type row, a primitive registration,
> a rule body) does **not** change this document and does not change the
> interpreter.
>
> **Authority**: `feature/vmi-layout-solver-cost-rework`.
> Design basis:
> [extensible-emission-architecture.md](../../process/extensible-emission-architecture.md) sections 1-3;
> prototype evidence:
> [spike-extensible/report.md](../spike-extensible/report.md);
> product concrete syntax: `VMIRuleEmitStepsEmitter.cpp` (build-time parser)
> and `VMIRuleStepInterpreter.cpp` (runtime interpreter).

## 0. Scope, normative status and non-goals

EDL is the data language that declares **how one VMI cast rule emits VPTO SSA**.
It has exactly three tables (design section 1.1):

| table | record | one record means |
|---|---|---|
| type table | `type` | a value or mask type: storage width, packing, granularity |
| primitive registry | `prim` | one ISA operation: operand roles, result count, type rule, builder |
| rule table | `rule` | one selection key plus one emit body |

The **rule framework reads only these three tables**.  The interpreter has no
branch that tests a rule id and no branch that tests a leaf/op name; both are
looked up.  Adding a rule that reuses an existing primitive is data only (E1).
Adding a type is a type-table row plus its type-system plumbing (E2).  Adding
an ISA op is exactly one primitive registration (E3).

Non-goals (explicitly out of the frozen surface):

- rule **selection**.  Predicates are evaluated before the body and never enter
  EDL (design section 5).  The body does not see them.
- memory / address / mask-arithmetic procedures.  They stay behind the
  record-level `call` escape (section 8) and are not part of the EDL body
  language.
- arbitrary arithmetic, comparison or control flow.  When a rule needs them, it
  either uses the closed type/mask/domain algebra or escapes through `call`.
- intermediate views and carrier types: derived from the bound result types and
  the layout relation (section 3), never declared with a `type=` clause.
- the zero vector: provided by a primitive, not a body literal.
- emission order: carries no semantics; acceptance is SSA isomorphism (9.1).
- source-index arithmetic: expression syntax in the grammar, not a semantic
  concept.

## 1. Concrete syntax (normative, Form A)

The product surface is the `VMIEmitRule.emitExpr` string.  The spike's
line-oriented `.edl` files are a **non-normative prototype spelling** of the
same abstract syntax (section 11); they are kept as spike evidence and must not
be extended.  All new declarations use Form A.

~~~text
program     ::= statement+

statement   ::= letStmt | forEachStmt

letStmt     ::= "let" bind "=" leaf ";"

bind        ::= "%" name
              | "%" name "[" indexExpr "]"        // result sink: writes a slot

leaf        ::= opName "(" [ argList ] ")"
argList     ::= arg ( "," arg )*
arg         ::= [ name "=" ] value

value       ::= int
              | ident                              // leaf attribute literal
              | "%" name [ "[" indexExpr "]" ]     // bound value or %src[...]

forEachStmt ::= "ForEach" "<" domain "," "%" name [ "," "%" name ] ">"
                "{" statement* "}"

indexExpr   ::= term ( "+" term )*
term        ::= int | "%" name | "Size(" domain ")"

domain      ::= "ResultChunks" | "SourceChunks" | "GSChunks"
name        ::= identifier
opName      ::= identifier
~~~

`indexExpr` addition is **expression syntax, not a semantic concept**: it is how
a source or slot index is written, not a body construct of its own.  There is no
`type=` clause; result types are derived (section 3).

Lexical rules: whitespace is insignificant between tokens; `;` terminates a
`let`; the `ForEach` block has no terminating `;`; comments are `//` to
end of line.  A program has at most one `ForEach` (section 6); a `ForEach`
is never nested.  The complete leaf vocabulary is the primitive registry
(section 7), not a fixed hard-coded list.

### 1.1 Worked examples

One `Vcvt` per result chunk (the `R_XF_16_32_LS2_C` body):

~~~text
let %v1 = Pset(bits=16);
ForEach<ResultChunks, %c> {
    let %out[%c] = Vcvt(part=EVEN, src=%src[%c], mask=%v1);
}
~~~

Explicit result slots plus an additive source index (the `R_XI_16_32_D2_C`
gap, S4 gap E; the spike proves the real SSA):

~~~text
let %v1 = Pset(bits=32);
ForEach<ResultChunks, %c> {
    let %e = Vcvt(part=EVEN, src=%src[%c], mask=%v1);
    let %o = Vcvt(part=ODD, src=%src[%c + Size(ResultChunks)], mask=%v1);
    let %out[%c] = Vor(lhs=%e, rhs=%o, mask=%v1);
}
~~~

## 2. Values, operands and result slots

- A **value** is one of: a bound input part (`%src[<index>]`), a let-bound
  value (`%name`), or a result slot producer (a `let %out[...] = ...`).
- A **slot** is `%out[<indexExpr>]`.  The expression is additive over
  constants, the `ForEach` index, the cardinality binding, and `Size(domain)`.
  Slots and source indices share this one expression algebra.
- A **leaf argument** is named per the primitive's signature
  (`prim.operand <name> <role>`); unnamed arguments bind by position.  There is
  no `type=` argument; result types are derived (section 3).
- The interpreter resolves a value operand against the environment built so
  far; it resolves a mask-role operand and requires the value to be a mask type.

### 2.1 Result-slot bijection (invariant B4)

After expansion, the slot instances of the result-producing leaves must be
exactly `{0 .. N-1}`, `N = |resultTypes|`.  The result vector is assembled by
slot index, never by emission order.  A duplicate is `E_SLOT_DUPLICATE`, an
out-of-range slot is `E_SLOT_OUT_OF_RANGE`, a missing slot is
`E_SLOT_BIJECTION`, and a slot produced by a non-result op is `E_SLOT_TYPE`
(this last one is invariant B5).

### 2.2 SSA sharing (DAG)

Sharing is expressed with a `let` name used more than once; there is no
`Seq`/`Split`/`Merge` construct.  A value with a single consumer may be
inlined or bound; the isomorphism relation is structural and does not
distinguish a shared subexpression from two identical copies.

## 3. Types: derived, not declared

The type table stores, per type name: `kind` (`vreg` or `mask`), the storage
element, the element bit width, the lane count, the granularity (`gran`), and
the packing relation (`packed`, `of`).  Storage bit width is derived from the
row: mask width = `bits`; vreg lane width = `elem_bits * packed`.

Types are **not** a body-language feature.  There is no `type=` clause: an
intermediate view or carrier type is derived from the rule's bound result types
and its layout relation, exactly as the product derives a non-sink leaf's type
from its result slot / merge chain and the primitive's `typerule`.  Providing a
new type is a type-table row plus the type-system plumbing (ODS / width /
predicate / legality), never a new expression form in a rule body.

A leaf resolves its result type in this order: (1) the bound result-slot type
when the leaf is a sink; (2) the derived type at the end of its merge chain;
(3) the primitive's `typerule` (for example `same_as_src` for a bitcast, or
`mask_bits` for a mask producer).

## 4. Masks and patterns

- **Static mask**: `Pset(bits=<int>, pattern=<PAT-token>)`.  The pattern is an
  ISA-level token from a closed set:

  ~~~text
  PAT ::= PAT_ALL | PAT_VL<n>
  ~~~

  `PAT_ALL` is the all-true mask; `PAT_VL<n>` activates the first `n` lanes.
  Omitting `pattern=` is exactly `PAT_ALL`; the default is stated, not implied.
  Which token a rule needs may be *derived* from the bound layout (for example
  `slots == 1 -> PAT_VL1`, otherwise `PAT_VL8`); that derivation is lowering,
  not a language construct, and the body only names the resulting ISA token.

- The mask **granularity** is not hard-coded per op: `bits` must equal the
  storage width of a bound source part or result part, and the mask type is then
  looked up in the type table by that width (type rule `mask_bits`).

- **Runtime mask**: the closed vocabulary adds `Plt(activeLanes) -> (mask,
  scalar)` for the runtime prefix mask.  It is a primitive, not a language
  construct.

- Trace/reconciliation must carry the resolved `pattern=`; otherwise a wrong
  pattern is not distinguishable from a correct one.

## 5. Domains and cardinality

`Size(domain)` is a **closed-form function of the binding**, never fitted from
an emitted count:

~~~text
Size(ResultChunks, b) = |resultTypes(b)|
Size(GSChunks, b)     = |sourceParts(b)|
Size(SourceChunks, b) = |sourceParts(b)|
~~~

A binding may override a domain cardinality explicitly; the override is
consumed before the closed form.  An unknown domain is
`E_DOMAIN_CARDINALITY`.  Static repetition is always expanded; EDL has no
second quantifier and no runtime loop.

## 6. Loop shape

`ForEach` is the only quantifier and a program declares at most one.  The
optional third element is the cardinality binding: `ForEach<Domain, %i, %n>`
binds `%n` to the cardinality so an index expression can address the other
half of a two-part domain (for example `%c + %n`).  A second or nested
quantifier is `E_FOREACH_CARDINALITY` at build time.

The expanded step count is the closed form `const + coeff * Size(domain)`; a
mismatch is `E_STEPCOUNT_FORMULA` (invariant B8).

## 7. Primitive registry

One record per ISA op:

~~~text
prim <Name> builder=<strategy> results=<n> ( op=<literal> | op_template=<tmpl> ) typerule=<rule>
  operand <name> <role>          // role: value | mask
  attr <name> <type> [required] [default=<v>]
~~~

- `op_template` fills `{attr}` holes from resolved attributes (no eval, no
  format string); an unfilled hole is an error.
- `builder` names one strategy from the **closed** set
  `{ value, mask, bitcast, interleave, unpack, dup }`.  `value` builds one
  op from the resolved operands; `mask` builds a mask producer with no value
  operands; `bitcast` short-circuits to identity when the source and result
  types agree; the remaining strategies are the named multi-result/whole-register
  constructors.  A strategy may read only the leaf context
  (binding, resolved operands, attributes, slot type); it may not test a rule id
  or a leaf name.
- `typerule` names one derivation from the closed set
  `{ result_slot, same_as_src, mask_bits, ... }`.
- A leaf naming an unregistered primitive is an error, never a fallback:
  the interpreter reports `unregistered primitive '<name>'` and fails the rule.

**E3**: a new ISA op that reuses an existing strategy and type rule is exactly
one `prim` record (spike measured 5 lines including a comment).  A genuinely
new construction form adds a new strategy to the closed set; that is framework
work, not a per-rule branch.

ISA-level operands and result arities live in the record, not in the body
syntax: `Vzunpack`/`Vsunpack` declare a `part` operand, and `Vintlv`/
`Vdintlv` declare two results.  Migrating those families therefore adds
registry records and strategies, not grammar.

### 7.1 Auto-derivation from ODS

The preferred registration source is `VPTOOps.td` ODS (operand names and type
constraints, result count, attribute names and types).  Empirical status is
recorded in
[ods-primitive-derivation-feasibility.md](ods-primitive-derivation-feasibility.md).
Until auto-derivation is adopted, the registry is hand-written at ISA-op
granularity; the record shape above is unchanged either way.

## 8. Record-level `call` escape

A rule body that cannot be expressed in EDL escapes with a record-level call:

~~~text
call <ProcName>              // + non-empty funcReason in the rule record
~~~

Conditions: `ProcName` is in `approvedEmitFuncs` (approved one name at a
time, not by category) and the rule records a non-empty reason.  The procedure
body is not reconcilable by the interpreter (the trace shows only the boundary
step `call/<proc>`), so a procedure escape **must** have a semantic oracle and
test coverage.  There is **no silent fallback**: a body that cannot be written
is reported (rule id, cell, reason, options, recommendation) and never rewritten
to a call.

## 9. Fixed interpreter semantics

~~~text
Lower(rule, binding) -> (SSA, slots, schedule)
~~~

Deterministic and independent of rule id and leaf name:

1. **Bind inputs**: `binding.sourceParts` become `%src[i]`; allocate an empty
   slot vector of length `|resultTypes(binding)|`.
2. **Expand domains**: for each `ForEach`, evaluate `Size(domain)` (section 5)
   and bind the loop index and cardinality.
3. **Resolve operands**: per the primitive signature, named or positional;
   evaluate `%src[<indexExpr>]` as an additive expression; look `%name` up in
   the environment; require mask-role arguments to be mask-typed.
4. **Resolve result types**: section 3 order.
5. **Construct**: look up the primitive's builder strategy and call it,
   producing `prim.results` values.
6. **Write slots / bind names**: evaluate each sink's slot expression and write
   the slot vector; bind non-sink results in the environment; finally check the
   B4 bijection (section 2.1).

Result-type resolution follows the product rule that a mask never determines a
value's type: the intermediate type of a value is the type of the sink at the
end of its merge chain, or the primitive's type rule.  There is no explicit
`type=` clause (section 3).

### 9.1 Canonical schedule and order-insensitivity

The interpreter also produces a deterministic **canonical schedule** (topological
order, declaration traversal order) solely so migration-time byte comparison is
possible.  Acceptance is order-independent: two emissions are isomorphic iff

- their input-type sequences agree;
- for every result slot `i`, the structural term of its producer agrees;
- the multiset of all node structural terms agrees;

where a structural term is `(op, canonical operands, result types, set
attributes)` and **omits the emission index**.  A semantic-free reordering
(part-major vs chunk-major) is therefore not a difference.

## 10. Diagnostics (normative codes)

| code | condition |
|---|---|
| `E_DOMAIN_CARDINALITY` | `Size(domain)` on an unknown domain |
| `E_SLOT_INDEX` | a slot expression is not evaluable in scope |
| `E_SLOT_OUT_OF_RANGE` | slot outside `{0..N-1}` |
| `E_SLOT_DUPLICATE` | two producers write one slot |
| `E_SLOT_TYPE` | a non-result op produces a slot (B5) |
| `E_SLOT_BIJECTION` | a slot is never produced (B4) |
| `E_STEPCOUNT_FORMULA` | expanded count != `const + coeff*domain` (B8) |
| `E_FOREACH_CARDINALITY` | a second or nested `ForEach` |
| unregistered primitive | leaf name absent from the registry |

## 11. Prototype (non-normative) correspondence

The spike's `.edl` spelling maps to Form A as follows.  It exists only to
demonstrate the mechanism (report E1/E2/E3) and is frozen as evidence, not as a
product surface.

| spike | Form A |
|---|---|
| `rule R ... endfor` | `VMIEmitRule` record with `emitExpr` |
| `foreach ResultChunks %c ... endfor` | `ForEach<ResultChunks, %c> { ... }` |
| `input=%src[%c]` | `src=%src[%c]` (operand name is the registry name) |
| `type=f16x2` | **not** a product surface: v1.1 derives the intermediate type (section 3) |

The spike's `input` is the prototype name for the registry operand that Form A
declares; the registry, not the syntax, decides the name.  No product file may
depend on the spike spelling.

## 12. Derivation expressions

Some rule facts are not static tokens but are derived from the binding.  EDL
expresses such a fact as a **derivation expression** in the leaf argument; the
interpreter computes it from a closed operator set and closed binding facts.
No rule id or rule family appears in the interpreter.

Grammar (extends section 1):

~~~text
patternArg ::= PAT-token
             | operator "(" product ")"
product    ::= factor ( "*" factor )*
factor     ::= int | fact
fact       ::= "slots" | "laneStride"
operator   ::= "getStaticPrefixPattern" | "getGroupSlotTruncPrefixToken"
~~~

Closed sets:

- **facts**: `slots`, `laneStride` - the bound source layout's accessors
  (`VMILayoutAttr::getSlots/getLaneStride`), not new vocabulary.
- **operators**: each entry names an existing product helper.

| operator | helper anchor | meaning |
|---|---|---|
| `getStaticPrefixPattern` | `VMIToVPTOConversionInternals.cpp:1001` | `PAT_ALLF` if <= 0, `PAT_VL<n>` if `n` is a supported lane count, else failure |
| `getGroupSlotTruncPrefixToken` | `VMIRuleEmitter.cpp` (extracted verbatim from the inline `evalGroupSlotTruncElementwise` selection) | `PAT_VL1` if `slots == 1`, else `PAT_VL8` |

**Evaluation** (generic): read the operator name, evaluate the product of closed
facts against the binding, call the named helper, intern the resulting token.  A
new operator is one registration in the closed set plus one evaluator entry,
exactly like a primitive registration.

**Diagnostics**: an unregistered operator or fact, a non-evaluable product, a
missing binding layout, or a helper result outside the ISA token set fails the
rule (`E_PATTERN_DERIVATION`).

Worked example (the group-slot mask family):

~~~text
let %v1 = Pset(bits=32, pattern=getGroupSlotTruncPrefixToken(slots));
let %m  = Pset(bits=32, pattern=getStaticPrefixPattern(slots*laneStride));
~~~

**Known divergence (recorded, migration period)**: for `slots == 1` and
`slots == 8` with `laneStride == 1` the two operators agree.  They can differ
for other slot counts because `getGroupSlotTruncPrefixToken` maps every
`slots != 1` to `PAT_VL8`.  The migration keeps the legacy per-family token and
records the divergence as a finding; unifying it needs separate ISA/numeric
evidence and is out of scope for the migration.

## 13. Freeze policy and change log

- **v1.0 (frozen)**: initial freeze.  Surface syntax (section 1), value/slot
  model (2), type algebra (3), masks/patterns (4), domains (5), loop shape (6),
  registry (7), escape (8), interpreter (9), diagnostics (10).
- A normative change requires: a version bump here; an entry below; and the
  build-time parser (`tools/pto-tblgen/VMIRuleEmitStepsEmitter.cpp`) and the
  product interpreter updated in the same change so the two cannot drift.
- A data-only change (type row, primitive record, rule body) requires none of
  these.

Change log:

| version | date | change |
|---|---|---|
| v1.0 | 2026-10-10 | initial frozen specification |
| v1.1 | 2026-10-10 | re-scope to ISA-level facts only: Pset `pattern`, unpack `part`, multi-result interleave are language/registry facts; intermediate views/types, zero vector, emission order and source-index arithmetic are derivation / primitive / acceptance concerns.  Drop the `type=` clause and the `Prefix(...)` pattern form. |
| v1.2 | 2026-10-10 | add derivation expressions (section 12): closed operator set {`getStaticPrefixPattern`, `getGroupSlotTruncPrefixToken`}, closed facts {`slots`, `laneStride`}, generic interpreter evaluation; no per-family branch. |
