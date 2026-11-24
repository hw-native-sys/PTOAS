<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Retiring the TD rule framework

## PDLL trial retirement (2026-10-27)

The experimental `vmi-parts-trial` branch was still compiled after the old TD
rule deletion. It registered PDLL patterns from `VMIParts4Trial.pdll` and
`VMICvtTrialPatterns.pdll`, built a separate PDL IR layout table through
`pto-pdll-layoutgen`, and used `pto.lowering.part*/pack*` bridge ops. None of
these supplied the default VMIPAT layout catalog or lowering path. The trial
branch, its pass option, bridge ops/verifiers, generator, test fixtures, and
trial-only comparison scripts have now been removed. Shared tests retain their
default-path lowering assertions. The default pass still registers generated
VMIPAT patterns and retains its C++ compatibility fallback. Historical PDLL
design/probe documents remain as records of the discarded experiment.

For this retirement slice, `ninja -j 4 pto-test-opt PTOASCompiler` completed
successfully after moving the default `OneToNVMIPATPattern` into
`VMIPATConversionPatterns.cpp`. Focused `llvm-lit -v` validation passed 12
tests covering cast, FP8 conversion, bitcast, and channel merge. The seven
bitcast full-matrix lit tests were started together but stopped after 256.58
seconds with all seven still running; they provide no pass result. The
changed-code checker reported `checked_files=60 errors=0 warnings=0`, and
`git diff --check` passed.

Current state: the old cast, memory, and layout rule TD framework and its
historical checker have been removed. The following audit records the
pre-removal dependencies and the temporary C++ compatibility path.

Decision: remove the cast, memory, and layout rule TD framework. Two orders are
possible: transfer directly to VMIPAT, or first restore the previous independent
C++ layout tables and lowering selectors and then delete TD. The latter keeps
the old separation between layout support and lowering as a temporary baseline.
The TD rule framework is currently active, so deleting its files without either
transfer breaks the default VMI pipeline.

The layout rule TD has now been removed from the build. The current generated
array bodies were copied into the four `VMILayoutSupport*Tables.inc` files in
the same order, leaving the C++ layout-query procedures and ABI unchanged.
An ordered text comparison recovered all 312 rows from the 27 former includes
(45 cast-legality rows and 267 other layout rows). The historical build tree
also contains an unused width-changing-bitcast generated file; it has no
product include in `HEAD` and was not copied.
Git history retains the earlier handwritten C++ rows: for example
`git show fff1cc10e^:lib/PTO/Transforms/VMI/VMILayoutSupportCastTables.inc`
shows preferred cast rows, and
`git show ec4eac5e6^:lib/PTO/Transforms/VMI/VMILayoutSupportTables.inc`
shows dense-load rows. The lowering side likewise retains shared C++ procedures,
but many registered
patterns still call TD-generated `findMemoryRule` or `VMIRuleLoweringDispatch`;
those selector paths need a C++ equivalent before deleting their TD inputs.

## Ownership observed before final deletion

| Rule family | Current source and consumer | VMIPAT replacement gap |
|---|---|---|
| Cast | `VMICastConvertRules.td`: 144 `R_` records. The 139 executable selector rows, 9 predicate registrations, and 4 derivation policies now live in C++; `OneToNVMIRuleCastOpPattern` remains registered for nine cast roots. The form-A text lives in `VMIRuleStepInterpreter.cpp`; the static ODS graphs now declare their own cast bridge bit. The old TD remains an input to historical inventory/checker tools, not product generation. | `tools/vmipat-gen/patterns/cast.py` covers selected extf/truncf signatures. The remaining cast pattern modules and `DEFAULT_PATTERN_IDS` cover selected signatures, with legacy fallback for the rest. |
| Memory and structural | The 69 selection rows from `VMIMemoryRules.td` now live directly in `VMIRuleEmitter.cpp` and drive the unchanged `findMemoryRule` C++ procedure calls. The TD records remain as input to historical inventory/trace tools; they no longer generate product code. | No load/store module exists in `tools/vmipat-gen/patterns/`. A graph alone cannot replace address, bounds, and side-effect handling without a typed memory contract. |
| Layout | Formerly `VMILegalityRules.td`: 357 `L_` records. The 27 product include bodies (312 rows, including cast legality) now reside in the four `VMILayoutSupport*Tables.inc` files, queried from `VMILayoutSupport.cpp` and the layout planner. The TD generator and its build outputs are removed. | `vmipat_gen.py` enables default layout relations only for channel split/merge and selected bitcast pattern IDs. `VMILayoutPlanner.cpp:1265-1350` falls back to legacy relations when no generated relation matches. |
| Form-A emission | The former `VMIEmitStepsText.gen.inc` raw string is now embedded byte for byte in `VMIRuleStepInterpreter.cpp`; `VMIRuleEmitter::driveSteps` remains active. The build no longer generates this table. | Delete only after the last rule using `emitExpr` has an executable VMIPAT graph and default selection. |
| Solver-cost bypass | `VMIRuleSolverCosts.gen.inc` had no C++ include or runtime query (`tools/pto-tblgen/README.md` previously recorded this). Its three `VMISolverCostRule` defs priced already retired rules. | Removed in this change: generator, build command, TD carrier, checker projection, and obsolete test. This is separate from the live layout cost model. |

## Transfer and deletion gates recorded before final deletion

The layout, memory, cast selection, predicate, derivation, and form-A portions
of the C++ baseline have been restored. The static ODS graph generator now
reads PTO ODS and `VMIStaticGroupSlotWiden.td` without including the old cast
rules. The cast and memory TD records still feed historical inventory,
candidate, predicate, and golden checks under `tools/vmi-rulegen`, including
CI invocations in `.github/workflows/ci.yml` and `ci_sim.yml`. Remove or
replace those consumers before deleting the remaining TD files. This
temporarily restores independent layout/lowering declarations while the final
VMIPAT aggregation is built.

The direct VMIPAT route is:

1. For each root/signature, make a VMIPAT pattern the default lowering, with
   full operand/result/attribute matching. Compare physical VPTO IR against
   the existing default path before removing its `VMIRuleEmitter` registration.
2. Move the same pattern's layout relation and multidimensional cost into the
   generated catalog. Check the layout allocator's chosen relation and cost
   against the old query for each supported signature; unsupported signatures
   must fail explicitly, not gain an accidental fallback.
3. Implement memory patterns with explicit address, bounds, mask, and effect
   contracts, then transfer `findMemoryRule` callers by root. Keep ODS operation
   definitions: these are the actual IR schema, not the rule framework.
4. After all consumers for a family have moved, delete its TD records, C++
   lookup/dispatch, TableGen backend, CMake outputs, and obsolete checker data
   in one change. Remove `VMICommon.td` only when no active rule classes or
   emitted tables depend on it. Do not preserve generated tables as handwritten
   copies; that would retain two sources of truth.

## Retirement completion

After restoring the C++ compatibility data and detaching the ODS static graph,
the only remaining consumers of `VMICommon.td`, `VMICastConvertRules.td`, and
`VMIMemoryRules.td` were the historical `tools/vmi-rulegen` projection/check
suite and its two CI workflow steps. This final deletion removes those three
TD files, the checker and its frozen process data, the unused cast/memory/
predicate/derivation/form-A TableGen backends, and both CI steps. The actual
`PTOOps.td` / `VPTOOps.td` ODS, ODS schema generator, and static physical graph
TD/backend remain in use. The C++ layout tables, selectors, and form-A
interpreter also remain as the temporary executable baseline. Old checker
evidence is available through Git history; its former candidate/golden gates
no longer run in CI. The live regression gate is the product build plus lit.
The final deletion rebuilt `pto-test-opt` and `PTOASCompiler` successfully,
passed five focused cast, memory, bitcast, and channel merge lit tests, and
passed the changed-code checker with 0 errors and 0 warnings. The two edited
CI workflow YAML files parsed successfully. The rebuilt static physical graph
include retained the same `edaa938b…` SHA-256 as before deletion.

## Verification of this slice

`ninja -C .work/build-recon -j 4 pto-test-opt PTOASCompiler` succeeded after
removing layout TD generation. The copied layout bodies were checked line for
line against the 27 former generated include bodies, totaling 312 rows.
With `VMI_RULEGEN_TBLGEN` set to LLVM 19 `llvm-tblgen`, the remaining
`tools/vmi-rulegen/tests` suite passed (222 tests). A 596-test `vmi_new` run
with 64 workers was stopped after 751 seconds; it was not a valid regression
result. Focused lit validation and the changed-code check are recorded in the
following verification step.

The next slice copied the 69 generated memory selector rows into
`VMIRuleEmitter.cpp` without changing their order or lookup. After removing the
memory TableGen build command, `ninja -j 4 pto-test-opt PTOASCompiler` and six
focused memory/structural lit cases passed. This does not retire the remaining
cast TD rules or the old inventory checks.

The cast selector slice copied all 139 executable rows into the same C++ file
in their former generated order and removed only the cast-table build command.
The focused `vmi_closure_batch5b_executable_rows.pto` plus four memory/bitcast
cases passed after a successful `pto-test-opt PTOASCompiler` build. Predicate,
derivation, emit-step, and ODS graph generation still consumed the TD records
at that checkpoint. The next slice copied the 9 predicate registrations and 4
derivation policy entries into C++, preserving their former generated order.
The `pto-test-opt PTOASCompiler` build and five focused lit cases passed.
The next slice embedded the canonical 20,087 byte form-A text in the existing
interpreter without changing its parser, then removed both emit-step build
outputs. The build and five focused lit cases passed again. Static ODS graph
generation remains active, but now reads only PTO ODS and its own physical
graph records. The new graph-local `emitCastBridge` bit replaces the lookup of
`VMIEmitRule.staticODSGroupSlotWiden`. After rebuilding `pto-tblgen` and
`pto-test-opt`, the generated 41,166-byte static graph include had the same
SHA-256 (`edaa938b96c2fc983c86b6cca3fa90fd2c0a681c28712c937596766fb0993d23`)
as the pre-detachment artifact in `.work/upstream-port/builds/port-upgrade-recon`.
It still contains two cast bridge functions and the `pto.vintlv` channel
merge graphs. The unused optional `ptoas-vmi-ods-bindings` target/backend was
removed; the PTO ODS schema and active static graph generator remain.
The initial full `tools/vmi-rulegen/tests` run used system LLVM 18 TableGen,
which omitted `!locs` in the form expected by two source-anchor tests. With
the LLVM 19 TableGen selected by this build, those two tests pass. A third
test still expected `evalBitcast` in the legacy dispatch although bitcast had
already moved to VMIPAT; its assertion is updated to check the absence of that
retired handler.
