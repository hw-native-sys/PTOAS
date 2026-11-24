<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase A-14 final scope decision and open items

> Status: **scope frozen**, with the A-15 recovery amendment folded in.
> This record captures the user's final scope decision, the achieved state at
> the A-13 HEAD plus the A-15 rule recovery, the known debts (deliberately not
> fixed), and the reproduction entry points. The A-15 document itself changes
> code; this record does not.

- Authoritative tree: `.work/upstream-port/workspaces/port-upgrade-recon`,
  branch `feature/vmi-layout-solver-cost-rework`, HEAD **ae85c32fd**
  (A-13 b8, `vmi: migrate pto.vmi.bitcast to the rule table`).
- Upstream design: [../vmi-lowering-rulebase-td-design.md](../vmi-lowering-rulebase-td-design.md)
  and [../vmi-lowering-rulebase-A0-emission-facts.md](../vmi-lowering-rulebase-A0-emission-facts.md).
- Sibling findings: [A2](A2-rule-emit-gaps.md) … [A13](A13-bitcast-migration-findings.md)
  (index in section 4.5).

## 1. Final scope decision (user decision)

### 1.1 unified->legacy stays as-is (upstream C++)

The whole `unified -> legacy` semantic layer, including the `pto.vmi.vcvt`
type expansion and direction classification, **stays in upstream C++**. It is
not migrated into TD and no new dispatch table is introduced for it. Concretely
this covers:

- `pto.vmi.vcvt` -> legacy op expansion by `classifyCvtDirection` in
  `lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:319-374` (`lowerVCvt`).
- op -> `VMIRuleOpClass` / packed-class selection, the vcvt direction, and the
  remaining layout-token classification (section 3.1).

`pto.vmi.vcvt` is therefore **excluded** from the TD scope and keeps its
current hand-written emitter.

### 1.2 TD carries the emission layer: 9 cast classes

The rulebase (TD data + shared interpreter: Python
`tools/vmi-rulegen/vmi_rulegen/{s1_rulebase,interp,vmi_procedures}.py` mirroring
C++ `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` plus the
`VMIRuleTable.gen.inc` generated table) owns legality, plans and emission for
these **9 legacy cast classes**:

`pto.vmi.extf`, `pto.vmi.truncf`, `pto.vmi.trunci`, `pto.vmi.extui`,
`pto.vmi.extsi`, `pto.vmi.fptosi`, `pto.vmi.fptoui`, `pto.vmi.sitofp`,
`pto.vmi.bitcast`.

### 1.3 Boundary in one line

| Layer | In TD? | Content |
|---|---|---|
| emission (Layer 2) | **yes** | the 9 cast classes: rules, plans, facts, generated table, `drive` path |
| unified->legacy dispatch (Layer 1) | **no** | `pto.vmi.vcvt` expansion/direction, op->class / packed-class / layout-token classification |

## 2. Achieved state (at ae85c32fd)

### 2.1 Rules, plans and facts per class

Total **100** rules in `s1_rulebase.S1_RULES`, all 100 present in the generated
C++ table (A-15 recovered four dense integer-widening keys). Counts:

| # | op | `VMIRuleOpClass` | rules | rule-id prefix | facts | pattern | findings |
|---|---|---|---:|---|---|---|---|
| 1 | `pto.vmi.extf` | `ExtF` | 19 | `R_XF_*` | shared F00–F27 fact set | residual (§3.3) | A2/A4/A5/A6 |
| 2 | `pto.vmi.truncf` | `TruncF` | 21 | `R_TF_*` | shared F00–F27 fact set | residual (§3.3) | A2/A4/A5/A6 |
| 3 | `pto.vmi.trunci` | `TruncI` | 11 | `R_TI_*` | F06, F25 (`fact_trunc_i_*`) | deleted (`OneToNVMITruncIOpPattern`) | A7 |
| 4 | `pto.vmi.extui` | `ExtUI` | 12 | `R_XU_*` | F06, F18/F20, F26/F27 (`fact_ext_ui_*`) | deleted (`OneToNVMIExtIOpPattern`) | A8/A15 |
| 5 | `pto.vmi.extsi` | `ExtSI` | 12 | `R_XI_*` | F06, F18/F20, F26/F27 (`fact_ext_si_*`) | deleted (`OneToNVMIExtSIOpPattern`) | A9/A15 |
| 6 | `pto.vmi.fptosi` | `FPToSI` | 14 | `R_FS_*` | F28–F31 (`fact_fp_to_si_*`) | deleted (`OneToNVMIFPToSIOpPattern`) | A10 |
| 7 | `pto.vmi.fptoui` | `FPToUI` | 4 | `R_FU_*` | F29/F30, F32/F33 (`fact_fp_to_ui_*`) | deleted (`OneToNVMIFPToUIOpPattern`) | A11 |
| 8 | `pto.vmi.sitofp` | `SIToFP` | 5 | `R_SF_*` | F34/F35 (`fact_si_to_fp_*`) | deleted (`OneToNVMISIToFPOpPattern`) | A12 |
| 9 | `pto.vmi.bitcast` | `Bitcast` | 2 | `R_BC_*` | F36–F38 (`fact_bitcast_*`) | deleted (`OneToNVMIBitcastOpPattern`) | A13 |

Plans live in `interp.py` (`_eval_bitcast`, `_eval_fp_to_si_*`, `_eval_ext_ui_*`,
`_eval_ext_si_*`, `_eval_trunc_i_*`, `_eval_same_layout_*`, …) and their C++
mirrors in `VMIRuleEmitter.cpp`; the shared procedure library is
`vmi_procedures.py` / `VMIToVPTOMaskInternals` etc.

### 2.2 Generated table and runtime default path

- Single source of truth: `s1_rulebase.S1_RULES` (100 rules at A-15).
- Generated C++ table: `lib/PTO/Transforms/VMIToVPTO/VMIRuleTable.gen.inc`
  (100 `R_*` entries). `--check-cpp-rule-table` reports **in sync**.
- Runtime default: `-vmi-to-vpto=vmi-rule-emit` defaults to **`drive`**
  (`include/PTO/Transforms/Passes.td:1346-1353`), dispatching through
  `VMIRuleLoweringDispatch` (`VMIRuleEmitter.cpp:3040`). `shadow` is the same
  emitter plus the `[VMI-RE]` plan trace; the hand-written-only `off` mode was
  removed in A-5.
- The hand-written paths cover only the layouts no rule keys.

### 2.3 Deleted hand-written patterns

Per-class deletions: `OneToNVMITruncIOpPattern` (A7),
`OneToNVMIExtIOpPattern` (A8), `OneToNVMIExtSIOpPattern` (A9),
`OneToNVMIFPToSIOpPattern` (A10), `OneToNVMIFPToUIOpPattern` (A11),
`OneToNVMISIToFPOpPattern` (A12), `OneToNVMIBitcastOpPattern` (A13), plus the
rule-owned shared handlers / dead paths deleted in A-4/A-5/A-6 (including the
A-6 extf residual carrier-widening path).

Kept only as residual (see 3.3): `OneToNVMIExtFOpPattern`,
`OneToNVMITruncFOpPattern`.

### 2.4 Acceptance snapshot

Shadow reports are the committed JSON/MD under `docs/designs/rulebase-td-skeleton/shadow/`
at the A-13 HEAD.

| Gate | Command | Result |
|---|---|---|
| rule emit | `--shadow-rule-emit` | `rule-emit.json`: modules **36/36** byte-identical, functions rule-emitted **103/103**, functions in a byte-identical module **103/103**, C++ plan L1/L2 **97/103** |
| byte diff (N=10) | `--shadow-byte-diff --runs 10` | `byte-diff.json`: entries **38/38**, observations **380/380**, `deterministic=true` |
| frozen replay | `--shadow-freeze` + `--shadow-rule-emit` rows | every `f32_to_bf16_pair_*` bitcast reports `rule=R_BC_WIDENING_C status=hit`; module byte-identical, L1/L2 artifact unchanged |
| op coverage | `--shadow-run` | `report.json`: bound **288/288**, emittable **288/288**, cases **95/95**, L1/L2/L3 **103/103**, visible 107 / latent 0 |
| generated table | `--check-cpp-rule-table` | in sync |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 candidates / 0 ties / 278 probes; 13 dispatch / 269 probes |
| lit/vmi_new | `llvm-lit -s -j 32 test/lit/vmi_new` | **617 / 565 / 52**; failure set name-identical to the archived DP arm (`baseline/four_arm_verdict.result.json`, `only_in_dp = only_in_now = []`) |
| lit/vpto | `llvm-lit -s -j 16 test/lit/vpto` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`, unchanged) |
| e2e gbmc-amp-dep | `run_host_vpto_validation.sh` `DEVICE=SIM COMPILE_ONLY=1`, CANN 9.0.0 | compare passed; kernel md5 **5603aabaa5f8d5904066a4b8af79bfe5** |
| e2e truncf-amp2 | same | compare passed; kernel md5 **d4fc02e38f41996277e8a823b69d058a** |
| changed-code compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=7, **errors=0, warnings=0** |
| handwritten-emit gate | `--check-no-handwritten-emit --phase P1` | `scopeOps=10`, **H_op=3**, **H_sym=2** (section 3.4) |

## 3. Known debts (not fixed, with reasons)

### 3.1 Semantic dispatch still lives in C++

`unified->legacy`, op->`VMIRuleOpClass`, packed-class selection, the vcvt
direction, and part of the layout-token classification remain in C++
(`VMILowerUnifiedToLegacy.cpp`, `VMIRuleEmitter.cpp:433-540, 3117`).
**Reason**: the final decision (1.1) keeps this layer as the upstream semantic
authority; moving it into TD would require a new dispatch table and is out of
scope.

### 3.2 `pto.vmi.vcvt` is not migrated

**Reason**: its semantics belong to the `unified->legacy` layer, which is
frozen as-is by (1.1). Its emitter is `lowerVCvt` in
`VMILowerUnifiedToLegacy.cpp`; the migration-manifest `pto.vmi.vcvt` entry is
superseded by this decision and must be re-scoped the next time the manifest is
touched (not in this doc-only change).

### 3.3 Residual hand-written paths after the A-6 wildcard

`OneToNVMIExtFOpPattern` and `OneToNVMITruncFOpPattern` remain registered for
the layouts no rule keys.  The A-6 `gs*` wildcard already owns every
`num_groups` anchor (gs1/gs2/gs4/gs8/...), so the residual is **not** the gs
family:

- extf: the **spine composite widening rows** (`dls(4,2)->d4`,
  `dls(2,2)->d2`, `dls(4,4)->d4`, `dls(2,4)->d2`), emitted by
  `tryLowerSpineCompositeWidening`
  (`VMIToVPTOPatternInternals10.cpp:290-347`).  The same-layout BF16-pair
  residual (`tryLowerSameLayoutBF16PairExtF`, `...:349-374`) is
  **unreachable**: `vmiRuleTableOwnsCastKey` returns true for every pair
  layout `isBF16SameLayoutCastPair` admits, all of which are keyed in
  `VMIRuleTable.gen.inc`.
- truncf: the 8-bit group-slot narrowing (`f32->f8`, slots 1/8, lane strides
  1/2/4) via `lowerGroupSlotTrunc` (`...:1062-1107`) and the 16-bit
  `d(4)->d(2)` factor pair via `lowerGenericTruncNarrowing` (`...:1290-1360`).
  The same-layout BF16-pair narrowing residual
  (`tryLowerSameLayoutBF16PairNarrowing`, `...:1022-1060`) is likewise
  unreachable, and the 16-bit `gs*` keys are owned by `R_TF_32_16_GS`.
- Evidence: the three short-vector lit cases
  (`vmi_to_vpto_short_vector_extend_store`,
  `..._narrow_store`, `..._narrow_store_l1`) fail if those classes are
  unregistered; the A-6 wildcard covers the rest of the group-slot keys.

Corrections to the pre-A-15 description (A-15 section 5): `gs16` is not a
BF16-pair shape (`isBF16SameLayoutCastPair` requires
`num_groups == elementCount` with `elementCount in {2,4,8}`); the corpus `gs16`
extf case is `f16->f32`, owned by `R_XF_16_32_GS`.  `d8` is not constructible:
the verifier restricts the deinterleaved factor to 2 or 4
(`lib/PTO/IR/VMI/VMIHelpers.cpp:312-317`, lit `vmi_layout_factor_invalid.pto`),
a bound the pair predicate now re-asserts.  The deinterleaved token now carries
a non-unit `lane_stride` (A-15 section 4), routing the reachable BF16-pair
`d+ls` shapes to the residual instead of the unit-stride rule key.

**Reason for not fixing the rest**: a finite rule set cannot key every `gs{n}`
(the table pins `gs*` wildcards per (op, width pair, packed class), but the
residual keys above are not all expressible without new plans), and deleting
the classes would break the three lit cases. The residual is reported rather
than hidden.

Out-of-corpus keys are verified only with structured / synthetic probes (no lit
case and no frozen golden; adding a lit case would move the 617 count). Such
probes are recorded in the A-7…A-13 findings.

> **A-16 update.**  The three residual forms named above are now keyed and
> emitted by the rule table, and their hand-written branches are deleted
> ([A16](A16-residual-spine-gs-d4d2-recovery-findings.md)).  The two pattern
> classes stay registered only for the A-15 section 4.4 strided same-layout
> BF16 pair (non-unit `d{factor}ls{stride}` on both sides), which still
> binds no rule, so `H_op`/`H_sym` remain **3/2**.

### 3.4 H_op / H_sym stop at 3/2

`--check-no-handwritten-emit --phase P1` reports `scopeOps=10`, **H_op=3**,
**H_sym=2** (verified: `H_op=3` fails closed on
`pto.vmi.extf`/`pto.vmi.truncf`/`pto.vmi.vcvt`; `H_sym=2` is the extf +
truncf registration count; the vcvt entry carries no `forbidden_registrations`).

| residual op | why the symbol stays | decision |
|---|---|---|
| `pto.vmi.extf` | `OneToNVMIExtFOpPattern` keeps the `gs1/gs2/gs4` / `gs16` / `d8` residual | keep (3.3) |
| `pto.vmi.truncf` | `OneToNVMITruncFOpPattern` keeps the `gs1/gs2/gs4` / 8-bit residual | keep (3.3) |
| `pto.vmi.vcvt` | `lowerVCvt` is the frozen Layer-1 authority | keep (3.2) |

**Consequence**: the design-doc target `0 / 0` is **not reachable under this
scope**. The metric is left honest at 3/2 instead of relaxing the manifest.

> **A-16 update.**  The three forms section 3.3 lists are migrated, so the
> symbols no longer keep those branches; they stay only for the A-15 strided
> BF16-pair residual.  The metric is still honestly **3/2**.
>
> **A-17 + re-scope update.**  A-17 keys and removes the two residual pattern
> classes, leaving the frozen Layer-1 `pto.vmi.vcvt` as the only in-scope
> hand-written emit (**1/0**).  Moving that manifest entry to `excluded`
> (section 5) leaves **H_op=0**, **H_sym=0** at P1/P2/P3; the table above is the
> pre-A-17 state.

## 4. Reproduction entry points

### 4.1 Shadow rulegen

The tool is a non-built standalone Python program
(`tools/vmi-rulegen/vmi-rulegen`, package `tools/vmi-rulegen/vmi_rulegen/`).
Shadow subcommands need a built `pto-test-opt` (pass `--pto-test-opt <build>/bin/pto-test-opt`;
otherwise it is searched on `PATH`).

```text
# S0: freeze the cast lit corpus golden (assign/bind/lower)
tools/vmi-rulegen --shadow-freeze --pto-test-opt <build>/bin/pto-test-opt

# op coverage + three-level plan diff (writes shadow/report.json, REPORT.md)
tools/vmi-rulegen --shadow-run --pto-test-opt <build>/bin/pto-test-opt

# rule-emit whole-module byte diff + [VMI-RE] trace L1/L2
tools/vmi-rulegen --shadow-rule-emit --pto-test-opt <build>/bin/pto-test-opt

# whole-module byte diff, N>=10 (writes shadow/byte-diff.json, BYTEDIFF.md)
tools/vmi-rulegen --shadow-byte-diff --runs 10 --pto-test-opt <build>/bin/pto-test-opt

# table / candidate / dispatch consistency (no build needed)
python3 tools/vmi-rulegen/vmi-rulegen --check-cpp-rule-table
python3 tools/vmi-rulegen/vmi-rulegen --check-candidates
python3 tools/vmi-rulegen/vmi-rulegen --check-dispatch
python3 tools/vmi-rulegen/vmi-rulegen --check-no-handwritten-emit --phase P1 \
  --migration-manifest docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json \
  [--registry-dump <build>/registry-dump.txt]
```

Recorded outputs: `shadow/{report,byte-diff,rule-emit}.json` and the matching
`*.md`; golden IR under `shadow/golden/<case>/`. The registry dump helper is
`tools/vmi-rulegen/registry-dump.sh --build-dir <ptoas-build>`.

### 4.2 lit

```text
llvm-lit -s -j 32 test/lit/vmi_new     # expect 617 / 565 / 52
llvm-lit -s -j 16 test/lit/vpto        # expect 630 / 629 / 1
```

(from the configured build dir; the failure set is compared name-by-name against
`docs/designs/rulebase-td-skeleton/baseline/four_arm_verdict.result.json`.)

### 4.3 End-to-end (recorded md5)

Runner: `test/vpto/scripts/run_host_vpto_validation.sh`, `DEVICE=SIM`,
`COMPILE_ONLY=1`, CANN 9.0.0. The case inputs (`gbmc-amp-dep`,
`truncf-amp2`) are **not present** in this worktree (A-4 section 6); the two
md5s below are the recorded results, reproduced through A-3..A-13:

| case | kernel md5 |
|---|---|
| `gbmc-amp-dep` | `5603aabaa5f8d5904066a4b8af79bfe5` |
| `truncf-amp2` | `d4fc02e38f41996277e8a823b69d058a` |

### 4.4 Compliance

```text
python3 .agents/skills/enforce-ptoas-code-compliance/scripts/check_changed_code.py \
  --repo . --base HEAD
```

A-13 record: checked_files=7, errors=0, warnings=0.

### 4.5 Findings index

| Doc | Content |
|---|---|
| [../vmi-lowering-rulebase-A0-emission-facts.md](../vmi-lowering-rulebase-A0-emission-facts.md) | emission-fact model, TD schema, shadow plan, workload split (anchor) |
| [README.md](README.md) | rulebase skeleton scope and non-build status |
| [A2-rule-emit-gaps.md](A2-rule-emit-gaps.md) | A-1 -> A-2 rule-emit gap list |
| [A3-drive-switch-findings.md](A3-drive-switch-findings.md) | `vmi-rule-emit` drive switch becomes default |
| [A4-packed-widen-findings.md](A4-packed-widen-findings.md) | dense 8-bit packed widening/narrowing + group-slot batch 2 |
| [A5-shared-handler-split-findings.md](A5-shared-handler-split-findings.md) | shared cast-handler split; `off` mode removed; residual list |
| [A6-gs-parameterization-findings.md](A6-gs-parameterization-findings.md) | `gs*` wildcard; extf residual carrier path deleted; part (b) start |
| [A7-trunci-migration-findings.md](A7-trunci-migration-findings.md) | TruncI migrated, pattern deleted |
| [A8-extui-migration-findings.md](A8-extui-migration-findings.md) | ExtUI migrated |
| [A9-extsi-migration-findings.md](A9-extsi-migration-findings.md) | ExtSI migrated |
| [A10-fptosi-migration-findings.md](A10-fptosi-migration-findings.md) | FPToSI migrated (14 rules) |
| [A11-fptoui-migration-findings.md](A11-fptoui-migration-findings.md) | FPToUI migrated (4 rules) |
| [A12-sitofp-migration-findings.md](A12-sitofp-migration-findings.md) | SIToFP migrated (5 rules) |
| [A13-bitcast-migration-findings.md](A13-bitcast-migration-findings.md) | Bitcast migrated (2 width-relation rules); final pre-freeze state |
| [A15-residual-gap-recovery-findings.md](A15-residual-gap-recovery-findings.md) | five A-7/A-8/A-9 gap keys adjudicated; four recovered byte-identically, one finding; behaviour-neutral tightenings; section 3.3 correction |
| [A16-residual-spine-gs-d4d2-recovery-findings.md](A16-residual-spine-gs-d4d2-recovery-findings.md) | the three A-14 section 3.3 residual forms keyed and rule-emitted byte-identically; eleven rule/plan rows; hand-written branches deleted; H_op/H_sym unchanged at 3/2 |
| [A17-strided-bf16-pair-migration-findings.md](A17-strided-bf16-pair-migration-findings.md) | the A-15 section 4.4 strided same-layout BF16-pair residual keyed and rule-emitted byte-identically; eight rule rows; the two pattern classes and their dead helpers deleted; H_op 3 -> 1 (frozen vcvt only) / H_sym 2 -> 0 |
| [P1-migration-findings.md](P1-migration-findings.md) | early P1 deletion blocker record |
| [S2-byte-diff-findings.md](S2-byte-diff-findings.md) | S2 strict whole-module byte diff |
| [baseline/README.md](baseline/README.md) | four-arm lit/vmi_new baseline (Tn 617/573/44, DP 617/565/52) |
| [coverage/migration-manifest.json](coverage/migration-manifest.json) | machine-readable §8.4 scope: the 9 cast ops; `vcvt`, `vunzip`, `vzip` excluded (H_op/H_sym 0/0) |
| [shadow/README.md](shadow/README.md) | S1/S2 shadow corpus and reports |

## 5. Superseded items

- **Re-scoped.**  The migration-manifest `pto.vmi.vcvt` entry was moved from
  `scope` to `excluded` when the manifest was next edited, with the reason
  recorded in
  [coverage/migration-manifest.json](coverage/migration-manifest.json): it is
  the Layer-1 `unified->legacy` authority frozen by section 1.1, so it is not
  migrated to TD and keeps its hand-written `lowerVCvt` emitter. Only the
  scope boundary moved: the symbol-absence and unique-entry criteria are
  unchanged, no other scope entry was touched, and no emit code changed.
- **Target now met.**  With `pto.vmi.vcvt` out of scope,
  `--check-no-handwritten-emit` reports `scopeOps=9`, **H_op=0**,
  **H_sym=0** at P1/P2/P3, so the design-doc target `H_op=H_sym=0` is reached.
  The pre-re-scope honest value was 1/0 after A-17 (section 3.4); it was 3/2
  when this record was written.
