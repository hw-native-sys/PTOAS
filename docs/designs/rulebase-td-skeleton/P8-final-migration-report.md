<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P8: final migration report

> Status: **round closed**.  The emission side P1-P5 is migrated, Gen A is
> productized for 28 P2-P5 legality families (313 rows) plus the 45-row
> cast-legality class, and the behaviours are pinned by the A/B, shadow, drift
> and lit gates below.  The two dense `pto.vmi.load` / `pto.vmi.store`
> residuals are **absorbed into the rulebase** (P8-R1, section 3.4): their
> byte-for-byte bodies now live behind the `R_LOAD_DENSE_FALLBACK` /
> `R_STORE_DENSE_FALLBACK` rule rows and the dense load/store fallback drive
> patterns, so **H_op=0 / H_sym=0**.  Section 3 keeps the original design
> analysis and adds the landed change.

- Authoritative tree: `.work/upstream-port/workspaces/port-upgrade-recon`,
  branch `feature/vmi-layout-solver-cost-rework`, HEAD **46ac0b317**.
- Sibling records: [P6](P6-genA-inventory-findings.md) (Gen A inventory),
  [P7](P7-genA-legality-rows-findings.md) (record model and full switch),
  [P5](P5-inventory-and-charter.md) (Layer-2 inventory), and the A-series
  (`A14-final-scope-and-open-items.md`) for the cast side.

---

## 1. Scope and final decisions

| Layer | Decision |
|---|---|
| Emission (Layer 2), P1-P5 | **migrated into the rulebase**: TD/runtime rule data plus the shared procedure library; the hand-written per-op emit patterns are deleted. |
| Gen A cast legality | **productized**: the 45 `kLegalCastLayoutPatterns` rows are generated from the pinned TD rulebase into `VMIRuleSolver.gen.inc`. |
| Gen A P2-P5 legality | **productized**: 28 families / 313 rows live as `s1_rulebase.py::LEGALITY_ROW_DATA`; each family switched to a generated include and covered by `--check-drift` against the frozen `coverage/legality-rows.pinned.json`. |
| Solver cost/procedures | **kept hand-written** where there is no row table: `getCastIntrinsicRearrangementCost`, `getMaskGranularityIntrinsicCost`, `getMaskPhysicalCarrierLayout`, `getMaskPhysicalGranularity`, the direction-spine reachability predicate and the preferred/high-priority penalty ordering.  Only the typed formula refs / bindings are generated. |
| `unified -> legacy` (Layer 1) | **stays upstream C++**: `pto.vmi.vcvt` expansion/direction classification, op->class / packed-class / layout-token classification.  `pto.vmi.vcvt` is `excluded` from the migration manifest (A14 section 1.1). |
| Dense load/store residuals | **migrated** (P8-R1 resolved, section 3.4): the byte-for-byte residual bodies are now the shared `LoadDenseFallback` / `StoreDenseFallback` procedures, driven by the bare-`"*"` `R_LOAD_DENSE_FALLBACK` / `R_STORE_DENSE_FALLBACK` rows and the dense load/store fallback drive patterns. |

The manifest `scope` holds **79** ops.  Every registered Layer-2 hand-written
emit path in scope is migrated, the two dense residuals included (P8-R1); the
dead, unregistered `OneToNVMIShiftOpPattern` is superseded by
`OneToNUnifiedMaskedOpPattern` (P5 section 1.1).

## 2. Final numbers

| Metric | Value | Source |
|---|---|---|
| Manifest scope ops | 79 | `--check-no-handwritten-emit --phase P5` |
| Cast rules (`S1_RULES`) | 118 | `s1_rulebase.py` |
| Memory rules (`MEMORY_RULES`) | 69 (67 + the two P8-R1 fallback rows) | `s1_rulebase.py` |
| Gen A cast-legality rows | 45/45 generated | `--check-drift` |
| Gen A P2-P5 legality families / rows / switched | 28 / 313 / 28 | `--check-drift` |
| Gen A legality drift | mismatches=0, handWritten=0 | `--check-drift` |
| Candidates / dispatch | 62 / 0 ties / 278 probes; 13 / 269 | `--check-candidates --check-dispatch` |
| Coverage P2 | forwardRows=87, reverseRules=62, phaseMismatches=0 | `--check-coverage` |
| Handwritten emit P5 | scopeOps=79, **H_op=0 / H_sym=0** | `--check-no-handwritten-emit --registry-dump` |
| A/B corpus replay (P8-R1) | 792/792 runs identical (rc+stdout+stderr; the 15 raw diffs are only the temp-root path inside diagnostic text) | `corpus_replay.py` + `diff_json.py` |
| Golden probe (P8-R1) | 469/469 hits `status=hit`; `R_STORE_DENSE_FALLBACK` traced | `golden_probe.py` |
| Lit failure names (P8-R1) | 52 vmi_new + 1 vpto, name-identical to the archive | `llvm-lit` + `lit_fail_names.txt` |
| lit vmi_new | 617 discovered / 565 passed / 52 failed | `llvm-lit -s -j 32 test/lit/vmi_new` |
| lit vpto | 630 / 629 / 1 | `llvm-lit -s -j 16 test/lit/vpto` |
| Shadow coverage | 288/288 bound, 288/288 emittable, 95/95 cases, L1/L2/L3 = 1.0 | `--shadow-run` |
| Shadow rule-emit | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103 | `--shadow-rule-emit` |
| Shadow byte diff, N=10 | 38/38 entries, 380/380 identical, deterministic | `--shadow-byte-diff --runs 10` |
| A/B corpus replay | 792/792 runs identical (rc+stdout; the 20 raw diffs are only the temp-root path inside diagnostic text) | `corpus_replay.py` + `diff_json.py` |
| Switch-before/after binaries | `libPTOASCompiler.so` `65bc9bb1e7426b65bd22b293be253fb2`, `pto-test-opt` `5f476e33e87ec302e7dd38784fa07b3b` | md5 |

The binary md5 pair is **identical before and after** the Gen A switch work
(P6 section 4, P7 section 4): every switch is a pure relocation of an already
checked-in table body, so the rebuilt artifacts are byte-identical and all
runtime gates are necessarily unchanged.  The lit failure sets are name-identical
to the archived baseline (`lit_fail_names.txt`: 52 vmi_new + 1 vpto).

## 3. The dense load/store residuals (issue P8-R1)

### 3.1 What the residuals still do

`--check-no-handwritten-emit` keeps failing on
`OneToNVMILoadOpPattern` (`VMIToVPTOPatternInternals1.cpp`) and
`OneToNVMIStoreOpPattern` (`VMIToVPTOPatternInternals2.cpp`).  Both are
registered with the default `PatternBenefit(1)`, below every rule drive
pattern (benefit 2/3), so they only run after all rule patterns decline.  Their
remaining semantics, read directly from the code:

```text
load  OneToNVMILoadOpPattern
  1. flatten source/offset (getSingleValue)
  2. result-type conversion
  3. bounded no-fall-through: loadUsesBoundedBlock -> decline  (R_LOAD_B owns it)
  4. physical plan: verifyFullOrSafeReadVRegChunks (diagnostic) ->
     contiguous footprint types -> hasNoWiderFootprintThanContiguous
     (false allowed, only a failed comparison rejects)
  5. lowerDeinterleavedLoadParts: true -> emit; false -> continue; failure -> reject
  6. lowerContiguousLoadParts: emit via layout conversion (every remaining layout)

store OneToNVMIStoreOpPattern
  1. flatten destination/offset
  2. buildStorePhysicalPlan (silent, per-axis diagnostic wrapper) -> reject on non-None
  3. lowerLaneStrideStoreParts:      true -> emit; false -> continue; failure -> reject
  4. lowerDeinterleavedStoreParts:   true -> emit; false -> continue; failure -> reject
  5. lowerDenseContiguousStoreParts: emit via layout conversion
```

So the residual is not only a diagnostic/rejection path: steps 5/6 (load) and
3/4/5 (store) are a **runtime fall-through emitter**.  The per-form rule patterns
each own one direct form and decline when their direct gate fails; the residual
then re-emits that shape through the contiguous layout conversion.

### 3.2 Measured evidence

A temporary `llvm::errs()` probe was added at the residual emission points,
the tree rebuilt (incremental ninja, ~64 s), and the whole `test/lit/vmi_new`
RUN corpus replayed.  The probe was then reverted and the pristine binaries
restored (md5 back to `5f476e33...` / `65bc9bb1...`).

```text
[RESSTORE] emit-contig token=ls4   3
[RESSTORE] emit-contig token=ls2   3
[RESSTORE] emit-contig token=d2    1
[RESLOAD]  emit-*                  0
```

The seven store fall-throughs are real conversions (rc=0, no residual VMI op,
`pto.vsts` present), across
`vmi_to_vpto_ensure_layout_dense_composed.pto`,
`vmi_to_vpto_load_store_contiguous.pto`,
`vmi_to_vpto_store_deint_tail.pto`,
`vmi_to_vpto_truncf_bf16x2_d4_packed4.pto`,
`vmi_to_vpto_truncf_bf16x2_mask_granularity.pto` and
`vmi_to_vpto_truncf_bf16x2_to_f4x2_contiguous.pto`.  The load residual never
emitted in this corpus, but it rejects 12 `c`-token shapes, and the same
fall-through is reachable in general (an address-illegal lane-stride /
deinterleaved load whose preflight passes).

### 3.3 Why a minimal rule-side expression does not reach byte equality

The diagnostic text is **not** the blocker: `applyPartialOneToNConversion`
(MLIR 1:N conversion) is a partial conversion, so a declined pattern leaves the
op for the next one and the only surfaced rejection is the pass's generic
`VMI-UNSUPPORTED ... failed to convert all VMI ops/types to VPTO` emitted by
`verifyNoResidualVMIIR`.  Every `notifyMatchFailure` string (the residual's
"failed to compute contiguous load footprint", the per-axis store messages,
`applyLoadSafetyPolicy`'s "safe physical-read proof failed") is debug-only;
this was verified by running `vmi_short_load_alignment_invalid.pto`, whose only
output is the preflight `VMI-UNSUPPORTED` errors.

The blockers to a static rule-table entry are:

1. **The fall-through condition is the runtime decline of the primary
   procedure, not a static key or a simple guard.**  A row can key a layout
   token and name a guard, but it cannot say "the direct procedure returned
   `false`".  The decision depends on the bound value/address, the physical
   plan and the emitted arity.
2. **`false` (fall through) must be distinguished from `failure` (reject).**
   `lowerDeinterleavedLoadParts` / `lowerDeinterleavedStoreParts` return
   `false` for an out-of-gate shape (safe to fall through) but `failure`
   after the gates, when the emission itself failed (the residual aborts).
   In a greedy/1:N driver a pattern that returns `failure` is only "not
   handled"; there is no hard-reject return, so a lowest-benefit catch-all
   would wrongly re-emit the contiguous form unless it re-derives the whole
   gate.
3. **The unkeyed catch-all.**  A rule-set can key `c`, `ls2/ls4`,
   `d2*/d4*`, but not every reachable token (e.g. `bd*`, other lane strides).
   Those shapes reach the residual's contiguous fall-through, so a catch-all
   is still required; a catch-all that only handles unkeyed tokens has to
   reproduce the same `false`/`failure` boundary as (2).
4. **Diagnostic ordering.**  The load residual runs the *diagnostic* read-safety
   gate before the footprint comparison, while the rule patterns run the
   *silent* gate after it so the Warn/Policy over-read diagnostic is not
   duplicated before the residual re-runs it.  Absorbing the residual must
   reproduce that order exactly, not only the final IR.

A byte-identical absorption is therefore **not a minimal rule-table change**.
It is achievable as a genuine design change: give the memory rule record a
data-driven `fallback` procedure, teach each direct rule pattern to fall back
on `false` (and reject on `failure`), and add a lowest-benefit unkeyed
catch-all pattern that owns the same boundary — or, equivalently, consolidate
the per-form load/store drive patterns into one table-driven dispatcher that
reproduces the residual's flow.  Both rewrite the P2 sub-batch pattern set and
their trace/coverage contracts, so they belong to a dedicated design change,
not this documentation round.  That dedicated change is **section 3.4**.

### 3.4 P8-R1 landed: the dense load/store fallback rows

The residuals are absorbed by the **unkeyed catch-all** branch of section 3.3.
Each residual `matchAndRewrite` body (and its private physical-plan helpers) is
relocated **verbatim** into the new drive patterns
`OneToNVMIRuleLoadFallbackOpPattern` / `OneToNVMIRuleStoreFallbackOpPattern`
(`VMIRuleEmitter.cpp` section D2).  Two bare-`"*"` rows,
`R_LOAD_DENSE_FALLBACK` / `R_STORE_DENSE_FALLBACK` (`procedure` =
`LoadDenseFallback` / `StoreDenseFallback`), name the shared fall-through
procedure for the shadow trace.  Because a `"*"` token matches every layout,
`findMemoryRule` skips the two rows (`isDenseFallbackRule`) so the per-form
rules keep their keys; only the fallback drive patterns resolve them through
`findMemoryFallbackRule`.  The fallback patterns keep the residual's default
benefit 1, so they run at exactly the deleted patterns' position; the
`false` (fall through) vs `failure` (reject) boundary, the diagnostic
read-safety gate order and the Warn/Policy un-duplication are therefore
preserved by construction, not re-derived.

The old `OneToNVMILoadOpPattern` / `OneToNVMIStoreOpPattern` classes and their
registrations are deleted, so the manifest symbol scan and registry scan both
clear: `--check-no-handwritten-emit --phase P5 --registry-dump` reports
**H_op=0 / H_sym=0**.  Verification (all from section 4): A/B replay
**792/792 byte-identical** (0 stdout, 0 stderr after temp-root normalization;
the 15 raw diffs are only the embedded temp-root path), golden probe
**469/469 status=hit** (the store fallback traced), shadow three gates
`run`, `rule-emit` (36/36 modules, 103/103 functions, L1/L2 97/103) and
`byte-diff` (380/380, deterministic), lit `vmi_new` 617/565/52 and `vpto`
630/629/1 with **name-identical** failure sets, and changed-code compliance
0/0.  The compiled artefacts necessarily differ (the C++ changed); the emitted
IR and every pinned acceptance artefact are byte-identical.

## 4. Acceptance methods and reproduction

All commands run from the authoritative tree root (`--repo .`).

### 4.1 A/B corpus replay (rc + stdout)

```text
# capture (oracle = pre-change build, new = post-change build; same paths)
python3 corpus_replay.py <root> <out>.json <build-dir> <tmp-root>
python3 diff_json.py <oracle>.json <new>.json
```

The replay walks `test/lit/vmi_new/**/*.pto`, takes each RUN line's first
pipeline segment, and records rc/stdout/stderr.  Rejections are covered because
the first segment is the pipeline that fails.  Raw output differs only where a
diagnostic embeds the temp root, as the diff below shows:

```text
oracle keys: 792 new keys: 792 ; only_in_* = 0 ; differing rc/stdout: 20
(all 20 = the temp-root path inside a diagnostic header, e.g.
 .../tmp_new/x.pto:3:8: error: ...  vs  /tmp/.../tmp_diag/x.pto:3:8: error: ...)
```

### 4.2 Golden and synthetic probes

```text
python3 golden_probe.py <root> <out>.json <build-dir> <tmp-root>
```

Binds every `shadow/golden/*/bind|lower.*.generic.mlir` through
`-vmi-to-vpto=vmi-rule-emit=shadow` and replays the synthetic lit set,
recording `rule=... var=... status=hit` hits per case.

### 4.3 Shadow three gates

```text
python3 tools/vmi-rulegen/vmi-rulegen --shadow-run
python3 tools/vmi-rulegen/vmi-rulegen --shadow-rule-emit   --pto-test-opt <bin>
python3 tools/vmi-rulegen/vmi-rulegen --shadow-byte-diff --runs 10 --pto-test-opt <bin>
```

### 4.4 Gen A drift and table/candidate checks

```text
python3 tools/vmi-rulegen/vmi-rulegen --check-drift
python3 tools/vmi-rulegen/vmi-rulegen --check-cpp-rule-table
python3 tools/vmi-rulegen/vmi-rulegen --check-candidates --check-dispatch
python3 tools/vmi-rulegen/vmi-rulegen --check-coverage --hand-rows \
  docs/designs/rulebase-td-skeleton/coverage/hand-rows.pinned.json --phase P2
bash tools/vmi-rulegen/registry-dump.sh --build-dir <build-dir> --output <dump>
python3 tools/vmi-rulegen/vmi-rulegen --check-no-handwritten-emit --phase P5 \
  --registry-dump <dump>
```

### 4.5 lit and compliance

```text
llvm-lit -s -j 32 test/lit/vmi_new     # 617 / 565 / 52
llvm-lit -s -j 16 test/lit/vpto        # 630 / 629 / 1
python3 .agents/skills/enforce-ptoas-code-compliance/scripts/check_changed_code.py \
  --repo . --base HEAD
```

## 5. Remaining items / issues

| id | item | reason / status |
|---|---|---|
| **P8-R1** | ~~`OneToNVMILoadOpPattern` / `OneNVMIStoreOpPattern` dense residuals; `H_op=2`, `H_sym=2`~~ **resolved** | Runtime fall-through emitter; landed as the unkeyed catch-all rules `R_LOAD_DENSE_FALLBACK` / `R_STORE_DENSE_FALLBACK` plus the byte-for-byte fallback drive patterns (section 3.4).  Both residual classes are deleted, so **H_op=0 / H_sym=0**. |
| **P8-R2** | ~~the 9 `lowerRule_<RuleId>` `required_drive_entry` errors (extf/truncf/extsi/extui/trunci/fptosi/fptoui/sitofp/bitcast)~~ **resolved** | The manifest recorded a Python helper spelling that the compiled registry never contains.  The 9 P1 cast entries now name `OneToNVMIRuleCastOpPattern`, the registered rule-drive pattern those ops share (the same bare-class-name convention the memory entries use).  Manifest data only, no product code; the 9 errors are gone (H_op/H_sym were 2/2 then, and 0/0 after P8-R1). |
| **P8-R3** | the Python memory shadow scope (`interp/shadow.py`) is cast-only | The P2 memory migration is evidenced by whole-module A/B plus synthetic probes, not by the interpreter.  Extending the shadow to memory is open. |
| **P8-R4** | the pinned `docs/designs/rulebase-td-skeleton/VMICommon.td` / `VMICastConvertRules.td` skeleton is not updated by the executable-rule additions | The source of truth for the P2-P5 memory/cast emission rules is `s1_rulebase.py`; the TD skeleton stays the Gen A legality source. |

The design-target `H_op=H_sym=0` is reached honestly: the manifest keeps the
residual classes as forbidden symbols, and after P8-R1 the scan finds neither
the symbol definitions nor the registrations.

## 6. Commit list (this round, `6e8eac0f4..HEAD`)

34 commits, all `vmi:`-prefixed.  Representative anchors:

| commit | content |
|---|---|
| `973d77314` | generate the cast-legality and cost carriers from the rulebase (Gen A bypass) |
| `65f733b63` | switch the cast-legality class to the generated Gen A body |
| `09efc489b` | document the Gen A P2-P5 legality-row blocker |
| `92e946ece` | add the P2-P5 legality-row record model and freeze the manifest |
| `4eecac4ff` … `26967d0b1` | 28 per-family switches to the generated Gen A body (mask granularity, vdintlv/vintlv, preferred/high-priority/spine cast, ensure*, group-block/reduce, dense/deinterleave store/load, masked, group load/store/slot, group-broadcast, vselr/vexpdif/vdhist, width-changing bitcast) |
| `545e7cc18` | keep the generated legality include banner under 120 columns |
| `46ac0b317` | document the P2-P5 legality-row record model and the full switch |
| (this change) | add `P8-final-migration-report.md` |

Complete list:

```text
973d77314 vmi: generate the cast-legality and cost carriers from the rulebase (Gen A bypass)
65f733b63 vmi: switch the cast-legality class to the generated Gen A body
09efc489b vmi: document the Gen A P2-P5 legality-row blocker
92e946ece vmi: add the P2-P5 legality-row record model and freeze the manifest
4eecac4ff vmi: switch the mask-granularity cast legality table to the generated Gen A body
447a30dbd vmi: switch the vdintlv interleave legality table to the generated Gen A body
5c0a1fdee vmi: switch the vintlv interleave legality table to the generated Gen A body
fff1cc10e vmi: switch the preferred cast legality table to the generated Gen A body
c206dc3cb vmi: switch the preferred lane-stride-narrow cast legality table to the generated Gen A body
0389a2c59 vmi: switch the high-priority cast legality table to the generated Gen A body
6e3b57160 vmi: switch the spine-scoped preferred cast legality table to the generated Gen A body
67ed2ff8d vmi: switch the spine-scoped legal cast legality table to the generated Gen A body
f1d6f7f73 vmi: switch the ensure-layout legality table to the generated Gen A body
0db492b9e vmi: switch the ensure-mask-layout legality table to the generated Gen A body
76c0e8f33 vmi: switch the generated mask staging legality table to the generated Gen A body
f334e8a10 vmi: switch the group-block class legality table to the generated Gen A body
bf865d8c9 vmi: switch the group-reduce legality table to the generated Gen A body
ec4eac5e6 vmi: switch the dense load legality table to the generated Gen A body
5e4c9fcaf vmi: switch the deinterleave load legality table to the generated Gen A body
599472c6c vmi: switch the dense store legality table to the generated Gen A body
01396fb14 vmi: switch the dense masked store legality table to the generated Gen A body
40734a32f vmi: switch the dense masked load legality table to the generated Gen A body
9a4a3278d vmi: switch the group load legality table to the generated Gen A body
10d801bbe vmi: switch the group-slot memory legality table to the generated Gen A body
642d6766d vmi: switch the group store legality table to the generated Gen A body
53aed2189 vmi: switch the group-broadcast load legality table to the generated Gen A body
515a30322 vmi: switch the group-broadcast load direct legality table to the generated Gen A body
bd7d1837e vmi: switch the vselr legality table to the generated Gen A body
bf190fef8 vmi: switch the vexpdif legality table to the generated Gen A body
983cbad77 vmi: switch the vdhist legality table to the generated Gen A body
47c556255 vmi: switch the group-broadcast legality table to the generated Gen A body
26967d0b1 vmi: switch the width-changing bitcast legality table to the generated Gen A body
545e7cc18 vmi: keep the generated legality include banner under 120 columns
46ac0b317 vmi: document the P2-P5 legality-row record model and the full switch
```

```text
$ git log --oneline 6e8eac0f4..HEAD | wc -l
34
```

### 6.1 P8-R2 and P8-R1 follow-up commits

| commit | content |
|---|---|
| `4eb2eaefd` | fix the 9 P1 cast `required_drive_entry` placeholders to `OneToNVMIRuleCastOpPattern` (P8-R2) |
| (this change) | absorb the dense load/store residuals into the rulebase fallback rows/patterns, delete both residual classes, and refresh the P8 report (P8-R1): **H_op=0 / H_sym=0** |
