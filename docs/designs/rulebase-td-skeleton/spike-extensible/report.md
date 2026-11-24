<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Experiment report: extensible emission framework spike

Status: **spike runs green (exit 0)**.  Authority tree
`feature/vmi-layout-solver-cost-rework`, worktree
`.work/upstream-port/workspaces/port-upgrade-recon`.  This report is the
evidence for section 7 of
[extensible-emission-architecture.md](../../process/extensible-emission-architecture.md);
all line counts below are measured on the files in this directory.

> Scope: the spike is an independent Python model.  It does not touch the build,
> the TD sources, the generated tables, or any product path.  Every earlier
> baseline still holds (vmi-rulegen checks unchanged; see the design document
> section 6).

## 1. What was measured

Command:

```bash
cd docs/designs/rulebase-td-skeleton/spike-extensible
python3 experiments/run_experiments.py
```

The run loads the base data set, emits the three real rules through the fixed
interpreter, and compares each emitted graph with the hand-transcribed legacy
procedure through the order-insensitive isomorphism check.  It then performs
the three extension experiments, re-hashing every framework source file before
and after each one, and finally runs the negative control.

## 2. Base result: data-driven SSA == legacy SSA (order-insensitive)

| rule | legacy procedure (anchor in the authority tree) | nodes | slots | verdict |
|---|---|---:|---:|---|
| `R_XF_16_32_LS2_C` | `evalLaneStrideSingleVcvt` -> `evalSingleVcvtPerChunk` (`VMIRuleEmitter.cpp:1517,1545`) | 2 | 1 | ISOMORPHIC |
| `R_TI_32_16_D2_C` | `evalTruncIFactorBody` (`VMIRuleEmitter.cpp:2517`) | 8 | 2 | ISOMORPHIC |
| `R_BC_EQWIDTH` | `evalBitcast` (`VMIRuleEmitter.cpp:1637`) | 1 | 1 | ISOMORPHIC |
| `R_BC_EQWIDTH` identity binding | `evalBitcast` identity short-circuit | 0 | 1 | ISOMORPHIC |

The comparison surface is exactly the acceptance wording: for every result
slot the structural term of its producer, and the multiset of all node terms.
A node term is (op, canonical operands, result types, set attributes).  The
emission schedule is not part of the term, so the check is order-insensitive.

Interpretation:

- `R_TI_32_16_D2_C` needs a source index that the current TD declaration
  cannot express.  The real declaration writes `src=%src[%c]` for both the
  EVEN and the ODD `Vcvt` (`VMICastConvertRules.td:611-612`), but the executor
  reads `sourceParts[partIndex * resultCount + chunk]`
  (`VMIRuleEmitter.cpp:2573-2577`, gap E in
  [S4-remaining-36-gap-list.md](../../process/S4-remaining-36-gap-list.md) section 5).
  The spike data writes `input=%src[%c + Size(ResultChunks)]` and reproduces
  the legacy SSA; the data language can express the fact that the current one
  cannot.
- `R_BC_EQWIDTH` reproduces the identity short-circuit: when the source and
  result types agree the builder returns the source and emits no node, as
  `evalBitcast` does (`identityPart`).

## 3. E1 - a fourth same-shape rule is data only

`R_XI_16_32_LS2_C` has the same body as `R_XF_16_32_LS2_C` (one EVEN
`Vcvt` per result chunk); only the match key and the bound types differ.  The
experiment appends it to the rule table.

- emitted graph: **isomorphic** to the legacy `evalSingleVcvtPerChunk` shape
  (2 nodes, 1 slot);
- **framework digest stable: True**;
- data added: **10 lines** (3 comments + 1 blank + 6 rule lines), one rule block.

Diff (conceptual file `data/rules.edl`, actual addition
`data/rules-e1-xi.edl`):

```diff
--- data/rules.edl
+++ data/rules.edl
@@ -23,3 +23,13 @@
   foreach ResultChunks %c
     let %out[%c] = Vbitcast(input=%src[%c])
   endfor
+# E1 addition: one more same-shape rule.  R_XI_16_32_LS2_C has the same body
+# as R_XF_16_32_LS2_C (one EVEN Vcvt per result chunk); only the match key and
+# the bound types differ.  Adding it changes no framework file.
+
+rule R_XI_16_32_LS2_C
+  key op=pto.vmi.extsi src_bits=16 dst_bits=32 src_layout=LS<2> dst_layout=C
+  let %m = Pset(bits=16)
+  foreach ResultChunks %c
+    let %out[%c] = Vcvt(part=EVEN, input=%src[%c], mask=%m)
+  endfor
```

## 4. E2 - a new packed type is a type-table entry

The probe rule names `f16x2`.  With the base table the interpreter reports
`unknown type 'f16x2'`; with the one-line addition it emits
(nodes=3, slots=1, the bitcast result carrying `f16x2`).

- **framework digest stable: True**;
- data added: **2 lines** (1 comment + 1 type record).

Diff (conceptual file `data/types.edl`, actual addition
`data/types-e2-f16x2.edl`):

```diff
--- data/types.edl
+++ data/types.edl
@@ -8,3 +8,5 @@
 type mask8  kind=mask gran=b8  bits=8
 type mask16 kind=mask gran=b16 bits=16
 type mask32 kind=mask gran=b32 bits=32
+# E2 addition: one packed type record.  No framework file changes.
+type f16x2  kind=vreg elem=f16x2 elem_bits=32 lanes=64 packed=2 of=f16
```

## 5. E3 - a new ISA instruction is one primitive registration

The probe rule uses `Vadd`.  With the base registry the interpreter reports
`leaf 'Vadd' is not a registered primitive`; with the one registration it
emits a `pto.vadd` node (nodes=3, slots=1).

- **framework digest stable: True**;
- registration added: **5 lines** (1 comment + 4 record lines).

Diff (conceptual file `data/primitives.edl`, actual addition
`data/primitives-e3-vadd.edl`):

```diff
--- data/primitives.edl
+++ data/primitives.edl
@@ -18,3 +18,8 @@

 prim Vbitcast builder=bitcast results=1 op=pto.vbitcast typerule=same_as_src
   operand input value
+# E3 addition: exactly one primitive registration for the new ISA instruction.
+prim Vadd builder=value results=1 op=pto.vadd typerule=result_slot
+  operand lhs  value
+  operand rhs  value
+  operand mask mask
```

## 6. Negative control: the check has discriminating power

| perturbation | rejected? |
|---|---|
| `R_XF_16_32_LS2_C` emitted with part ODD instead of EVEN | True |
| `R_XI_16_32_LS2_C` graph compared against the `R_XF` (f16/f32) oracle | True |
| `R_TI_32_16_D2_C` with result slots 0 and 1 swapped | True |

## 7. Extensibility metric (the real change surface)

| item | files | lines |
|---|---:|---:|
| Fixed framework (`eel/*.py`, incl. oracle + isomorphism) | 8 | 1157 |
| of which the interpreter itself (`eel/interpreter.py`) | 1 | 258 |
| Data language, base set (`types.edl`, `primitives.edl`, `rules.edl`) | 3 | 55 |
| E1 addition (`rules-e1-xi.edl`) | 1 | 10 (3 comments + 1 blank + 6 rule lines) |
| E2 addition (`types-e2-f16x2.edl`) | 1 | 2 (1 comment + 1 type row) |
| E3 addition (`primitives-e3-vadd.edl`) | 1 | 5 (1 comment + 4 record lines) |
| Experiment driver (`run_experiments.py`) | 1 | 344 |

The framework count is the one-time cost of the mechanism.  After it exists,
every same-shape rule (E1) and every new type (E2) is data, and a new ISA op
(E3) is one registration record.

## 8. Limits (what the spike does not establish)

1. **Not MLIR.**  The spike models types, operands and slots, not the MLIR
   type system or the verifiers.  Real type legality, VRegType construction and
   `pto.*` verifier behavior are out of scope; the design maps them to the
   type-system layer (design section 4).
2. **Hand-transcribed oracle.**  `eel/legacy.py` mirrors `eval*` procedures
   by hand.  It is grounded by file:line anchors and by the `[VMI-RE]` step
   sequences in `emission-inventory.json`, but it is a second implementation,
   not the running product.
3. **No numeric or simulator oracle.**  The spike compares SSA shape only.
   Hardware numerics, mask pattern semantics and rounding still need the CA
   model / golden route described in the design section 7.3.
4. **Sharing topology is not distinguished.**  The canonicalization is
   structural; a shared subexpression and two identical copies compare equal.
   No spike rule exercises that difference.
5. **No performance measurement.**  The design section 8 lists interpreter
   performance as an open risk; the spike is small and makes no timing claim.
6. **Synthetic E2/E3 probes.**  `R_E2_F16X2_PROBE` and `R_E3_VADD_PROBE` are
   probes for the mechanism, not real rules.  E1 uses a real rule.

## 9. Reproduction

```bash
cd docs/designs/rulebase-td-skeleton/spike-extensible
python3 experiments/run_experiments.py          # exit 0, writes results.json
```

`experiments/results.json` is the machine-readable summary;
`experiments/last-run.txt` is the captured reference stdout.
