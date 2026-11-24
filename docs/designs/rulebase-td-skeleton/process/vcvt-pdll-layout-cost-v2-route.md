<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# `vcvt` PDLL Layout and Cost v2 Route

## Attribute Projection Prototype

`pto-pdll-layoutgen --v2` is an opt-in, partial projection of structured PDL
root attributes. It records exact fixed string attributes and the recognized
`NoRounding`, `NoRoundingOrPmode`, `DefaultRoundR`, `LegalSaturate`, and
`NoOptionalCvtAttrs` predicates. A missing `rootAttrs` key means unconstrained,
not absent; `{"presence": "absent", "values": []}` explicitly forbids the
attribute. Unknown constraints, contradictory predicates, and root attribute
wildcards without a finite known predicate cause the command to fail before
writing a table. The two-argument format-version-1 output remains unchanged.

The current complete generated `VMIPartsTrial.pdl.mlir` is not projectable as
v2: extraction stops at `CvtBF16ToF16C_128_A`, whose `saturate` root attribute
is an unconstrained wildcard. The v2 JSON does not model rewrite graphs,
physical cost, certification, or allocator legality.

## Current Boundary

This is a design route, not an implemented allocator feature. The default
`pto-pdll-layoutgen` invocation reads a pattern's `TrialSignature` and emits
`pattern`, `rootOp`, `source`, and `results` in format version 1
([extractor](../../../../tools/pto-pdll-layoutgen/pto-pdll-layoutgen.cpp),
lines 49-120 and 139-166). The build already expands the TD-generated PDLL
to `VMIPartsTrial.pdl.mlir` before extracting JSON
([CMakeLists.txt](../../../../lib/PTO/Transforms/CMakeLists.txt), lines
55-92). The JSON has a test consumer, but no allocator reader; the test
currently expects 1623 rows
([check_pdll_layout_table.py](../../../../test/lit/vmi_new/Inputs/check_pdll_layout_table.py),
lines 13-18).

The current TD vocabulary has source/result type and layout, graph ID,
saturation, rounding, mask fields, and mask ownership
([VMICvtTrialPatterns.td](../../../../lib/PTO/Transforms/VMIToVPTO/VMICvtTrialPatterns.td),
lines 9-29). It does not yet contain the certified group-slot rows. The
generator creates root attribute matches and native constraints at lines
103-177 of `gen_vcvt_trial_pdll.py`; for prelude-owned masks it emits `PAT_ALL`.
The 146 certified group-slot graphs use five
different mask literals, so this generator cannot reproduce their exact
emission unchanged.

The certification boundary is the 146 `1111` cells in
[vcvt-group-slot-physical-graphs.md](vcvt-group-slot-physical-graphs.md):
verifier, legacy layout validation, direct VPTO, and legacy VPTO all succeed,
and the two complete outputs match. The other 78 verifier-valid group-slot
cells and 12 `N != G` controls are boundary evidence, not legal rows. PDLL
signature extraction alone does not establish legacy support or runtime
correctness. This route proposes no allocator claim beyond those 146 cells.

## Proposed v2 Row

One expanded PDLL pattern/source-type alternative produces one row. Parse
types and attributes as MLIR objects, then serialize structured fields; do
not use the printed type or a pattern-name prefix as the runtime query key.
The exact field names below are proposed, not present in format version 1.

```json
{
  "formatVersion": 2,
  "pattern": "stable-pattern-id",
  "rootOp": "pto.vmi.vcvt",
  "source": {"elementCount": 8, "elementType": "f16", "layout": "group-slot-layout"},
  "results": [{"elementCount": 8, "elementType": "f32", "layout": "group-slot-layout"}],
  "rootAttrs": {
    "rounding": {"presence": "absent-or-value", "values": ["R"]},
    "saturate": {"presence": "required", "values": ["SAT"]},
    "pmode": {"presence": "absent"}
  },
  "emission": {
    "sourceParts": 1,
    "resultParts": 1,
    "ops": [{"op": "pto.vcvt", "inputs": ["source.0", "mask.0"], "attrs": {}}],
    "roles": {"conversion": 1, "maskSetup": 1, "unpack": 0,
              "interleave": 0, "merge": 0, "reinterpret": 0, "constant": 0}
  },
  "certification": "group-slot-146-intersection"
}
```

The example is a field sketch, not a measured cell. A real row must retain
the exact layout parameters (`num_groups`, `slots`, `lane_stride`), exact
element spelling and signedness, physical attributes, mask literal, and
ordered SSA ports. `rounding`, `saturate`, and `pmode` require explicit
presence/value predicates. A wildcard PDLL attribute is not an exact value:
`DefaultRoundR` accepts absent or `R`, whereas `NoOptionalCvtAttrs` requires
all three attributes absent and `LegalSaturate` accepts `SAT` or `NOSAT`
([VMIParts4Trial.pdll](../../../../lib/PTO/Transforms/VMIToVPTO/VMIParts4Trial.pdll),
lines 379-383 and 702-719). An unknown native constraint or native rewrite
must leave the row unprojected until its semantics are modeled.

## Remaining Staged Implementation

1. Author fixed group-slot TD/PDLL variants for the certified cells only.
   Preserve each cell's exact type, `N=G`, layout, root attributes, mask
   pattern, and physical graph. The current TD generator accepts the audited
   counts 1/2/4/8 but needs group-slot layout and mask-literal handling
   ([gen_vcvt_trial_pdll.py](../../../../lib/PTO/Transforms/VMIToVPTO/gen_vcvt_trial_pdll.py),
   lines 25-37 and 145-154). Recheck all four stages and complete direct/legacy
   output equality before granting a row certification.
2. Extend the v2 projection to inspect the `pdl::RewriteOp` region. It already
   reads structured root-attribute predicates, and the compiled PDL inlines fixed rewrite
   operations; for example its `vcvt` rewrite contains parts, mask, `vcvt`,
   pack, and replace operations. Retain the ordered SSA graph and count each
   physical operation by role. Exclude logical `pto.lowering.partN` and
   `pto.lowering.packN` scaffolding from physical cost; preserve them as port wiring.
   Fail closed on operations or constraints without a role definition. Keep
   the version-1 output stable until version-2 consumers and tests exist.
3. Generate a typed, build-time lookup from certified v2 rows and query it
   for `VMICvtOp` in `VMILayoutRelationProvider::enumerateRelations`, ahead of
   the legacy cast branch
   ([VMILayoutPlanner.cpp](../../../../lib/PTO/Transforms/VMI/VMILayoutPlanner.cpp),
   lines 1302-1365). The planner currently excludes `VMICvtOp` from
   `isVMILayoutCastOp` and skips it as a pre-lowering unified op (lines 195-197,
   882, 970, and 1086; [VMILayoutOpClasses.cpp](../../../../lib/PTO/Transforms/VMI/VMILayoutOpClasses.cpp),
   lines 24-26). Offer only rows whose exact type, layout, and attribute
   predicates match. Keep existing fallback for forms outside the certified
   set; a v2 JSON file by itself changes no allocation behavior.
4. Attach role counts to the relation and teach the physical cost model to
   accept this `vcvt` relation. Today it handles only the legacy cast class
   ([VMILayoutCostModel.cpp](../../../../lib/PTO/Transforms/VMI/VMILayoutCostModel.cpp),
   lines 1276-1285); its width-based `buildCast` cannot represent BF16
   interleave or unit-stride integer unpack graphs (lines 1516-1585).
   Keep conversion, mask setup, constants, and reinterpretation separately
   from layout rearrangements. The existing physical cost counts semantic
   actions separately and charges rearrangements (lines 143-181).
5. Test extraction against exact PDL patterns, compare projected roles and
   ordered wiring with all 146 captured VPTO graphs, then test allocator
   enumeration and selection on the same cells and on rejected attribute,
   type, `N != G`, and direct-only controls. Do not infer legality from the
   existing width/type-class cast tables: their matcher ignores `vcvt` root
   attributes, and their operation validation is only a null/layout check
   ([VMILayoutSupport.cpp](../../../../lib/PTO/Transforms/VMI/VMILayoutSupport.cpp),
   lines 726-766;
   [VMILayoutSupportSolverQueries.inc](../../../../lib/PTO/Transforms/VMI/VMILayoutSupportSolverQueries.inc),
   lines 212-222).

The solver's present selection order prioritizes data couplings, visible
lane strides, stride weight, and preference
([VMILayoutConflictSolver.cpp](../../../../lib/PTO/Transforms/VMI/VMILayoutConflictSolver.cpp),
lines 383-460). `intrinsicRearrangementCost` contributes to physical total
and pruning, but does not alone rank an unpack-heavy row below a one-`vcvt`
row. A policy change to use more operation roles in selection requires an
explicit scoring decision and regression tests. The `VMICvtOp` verifier
([VMICvt.cpp](../../../../lib/PTO/IR/VMI/VMICvt.cpp), lines 578-625) and
legacy conversion path
([VMILowerUnifiedToLegacy.cpp](../../../../lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp),
lines 319-373) remain separate gates for every advertised row.
