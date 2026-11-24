<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P2 sub-batch 3: masked_load / gather / expand_load findings

> Status: **landed and measured**.  The three direct pointwise memory ops are
> migrated to the rulebase in one change: the memory rule rows
> `R_MLOAD_C` / `R_GATHER_C` / `R_EXPAND_C`, the three shared procedures in
> `VMIToVPTOPatternInternals2.cpp` and the three C++ drive patterns in
> `VMIRuleEmitter.cpp` are landed, the hand-written conversion patterns are
> deleted, and every replayed RUN argv (including the rejection and warning
> paths) is byte-identical to the pre-deletion build.  The templates are
> [P2-subbatch2a-load-lane-stride-findings.md](P2-subbatch2a-load-lane-stride-findings.md)
> through
> [P2-subbatch2f-bounded-and-d4-findings.md](P2-subbatch2f-bounded-and-d4-findings.md);
> the P2 scope plan is
> [P2-memory-inventory-and-charter.md](P2-memory-inventory-and-charter.md).

## 1. Authoritative tree and change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `1bc8bed1f` (the 2f commit).
- Pre-deletion oracle: the `1bc8bed1f` build of `pto-test-opt` (md5
  `524386cfeccc00fa1e9239d3cb4dbb73`) and of the Python-embedded compiler
  `libPTOASCompiler.so` (md5 `24c4a818341b9d5473dadbfb6130efb4`), both
  captured before the edits.  Post-change binaries: `pto-test-opt`
  `dc8fa0013e0e9d5a9e3251c57407e30f`, `libPTOASCompiler.so`
  `8002f53995bd0c21c7defa5532e049ae`.
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the three
    `MEMORY_RULES` rows, the `CPP_MEMORY_OP_CLASS` entries and the
    `fact_memory_contiguous_class` fact.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the
    `MaskedLoad`/`Gather`/`ExpandLoad` op classes, the three procedure
    forward declarations and the `OneToNVMIRuleMaskedLoadOpPattern` /
    `OneToNVMIRuleGatherOpPattern` / `OneToNVMIRuleExpandLoadOpPattern` drive
    patterns.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals2.cpp` -- the
    shared `lowerMaskedLoadParts` / `lowerGatherParts` /
    `lowerExpandLoadParts` procedures (and their part helpers); the three
    hand-written pattern structs are deleted.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the three
    drive-pattern registrations; the deleted registrations are removed.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` -- the
    three P4 scope entries.

## 2. Form inventory (measured at 1bc8bed1f)

**Frozen corpus** = the golden bind IR
(`shadow/golden/*/bind.*.generic.mlir`).  The three ops have **0 / 0 / 0**
frozen occurrences, so this sub-batch has no byte-level golden and is evidenced
by whole-module RUN-argv A/B plus synthetic probes (the same situation as
sub-batches 1, 2a, 2b, 2c+2d, 2e, 2f for their memory-only forms).  The lit
corpus is `test/lit/vmi_new`: `masked_load` 4 occ / 2 files, `gather` 5 / 4,
`expand_load` 12 / 7.  Every lit case of the three ops except the two
`expand_load` lowering cases is a **rejection** case (the shape preflight is
the diagnostic source), so the synthetic probes provide the positive-hit
evidence.

The three ops share one shape-preflight contract: every result / indices /
passthru / mask port must carry an assigned **contiguous** layout
(`checkSupportedMaskedLoadShape`, `checkGatherLayoutAndSource`,
`checkSupportedExpandLoadCommonShape`).  That preflight still owns every
rejection; the rule patterns are the sole emitters after the deletion.

**masked_load axes** (deleted pattern, P2:13-102@1bc8bed1f):

| # | axis | source | effect |
|---|---|---|---|
| A1 | result/passthru/mask layout | `VMILayoutAttr::isContiguous` | the shared contiguous class token `c` |
| A2 | load-safety policy (G04) | `VMILoadSafetyPolicy` | `verifyFullOrSafeReadVRegChunks` acceptance remark/warning or `Error` rejection |
| A3 | mask granularity | bound mask type | `vsel` mask operand, procedure input |
| A4 | physical arity | converted result types | one `vlds`+`vsel` per part |
| A5 | pointer/memref source | `getSingleValue` + shape preflight | `vlds` over the converted source |

**gather axes** (deleted pattern, P2:104-192@1bc8bed1f):

| # | axis | source | effect |
|---|---|---|---|
| B1 | result/indices/passthru/mask layout | `isContiguous` + full chunks | the contiguous class token `c` |
| B2 | result element width | `getPTOStorageElemBitWidth` | 16-bit `pto.vgather2`, otherwise `pto.vgather2_bc` |
| B3 | static all-active mask | `isStaticAllActiveMask` | skip the trailing `vsel` |
| B4 | pointer source | shape preflight | `pto.vgather2_bc` is pointer-only |

**expand_load axes** (deleted pattern, P2:194-367@1bc8bed1f):

| # | axis | source | effect |
|---|---|---|---|
| C1 | result/passthru/mask layout | `isContiguous` | the contiguous class token `c` |
| C2 | static all-active mask | `isStaticAllActiveMask` | `pto.vlds` per part |
| C3 | runtime mask | the `!C2` branch | `pto.addptr` + `pto.vdup` + `pto.vusqz` + `pto.vgather2_bc` + `pto.vsel` |
| C4 | load-safety policy (G04) | `VMILoadSafetyPolicy` | the static branch's read-safety acceptance/rejection |

**Lane stride.**  The deleted patterns never read the lane stride; the preflight
only requires the contiguous class.  Three probes at `1bc8bed1f` bound the
reachable set: a `masked_load` or `expand_load` with
`contiguous, lane_stride = 2` is rejected by the preflight (padding lane /
no safe-read proof), so the rule's unit-stride `c` token is unreachable for
them; a 16-bit `gather` with physical arity 1 and `lane_stride = 2` passes
the preflight, and the deleted pattern emitted `pto.vgather2` with the
physical b32 mask, which the VPTO verifier then rejects
(`must be !pto.mask<b16>`).  The rule patterns therefore guard on
`VMILayoutAttr::isContiguous()` (not on the unit-stride layout token) and map
every contiguous lane map onto the one `c` row; the gather probe is
rc/stdout-identical between the oracle and the rule path, failure included.

## 3. Sub-batch selection and order

The three ops are migrated in one change because they share the contiguous-class
key, the "validate operands + delegate the whole emission" pattern shape and the
shape-preflight diagnostic source.  They are implemented in increasing internal
branching order:

1. **masked_load** first: one procedure with a single load-safety gate and one
   partwise `vlds`+`vsel`.
2. **gather** second: adds the element-width `vgather2`/`vgather2_bc` choice
   and the static-all-active `vsel` elision.
3. **expand_load** last: adds the static all-active vs runtime-mask branch and
   the runtime `addptr`/`vdup`/`vusqz`/`vgather2_bc`/`vsel` sequence.

Each step stayed independently buildable and testable.  No variant key is needed:
unlike 2f's bounded load, the static/runtime `expand_load` branch is a
procedure input inside one contiguous-class row, and the load-safety policy is a
cross-cutting procedure input shared with masked_load.

## 4. Rule, plan and fact

    {"R_MLOAD_C",  VMIRuleOpClass::MaskedLoad, "c", "MaskedLoad"},
    {"R_GATHER_C", VMIRuleOpClass::Gather,     "c", "Gather"},
    {"R_EXPAND_C", VMIRuleOpClass::ExpandLoad, "c", "ExpandLoad"},

- **Plan**: one `call:<procedure>` step.  The shadow trace prints
  `[VMI-RE] ... rule=R_MLOAD_C var= status=hit steps=1` (likewise `R_GATHER_C`,
  `R_EXPAND_C`) with `op=call part=MaskedLoad` / `Gather` / `ExpandLoad`.
  No new step vocabulary is added: the `call` kind introduced by sub-batch 1
  already covers all three.
- **Fact**: the static key is the contiguous class token `c`; the dynamic facts
  are procedure inputs read from the bound types, exactly as the deleted
  patterns read them.  `fact_memory_contiguous_class` documents the
  `isContiguous()` class guard on the Python side.
- **Procedure**: `lowerMaskedLoadParts` / `lowerGatherParts` /
  `lowerExpandLoadParts` (VMIToVPTOPatternInternals2.cpp) are the byte-for-byte
  extractions of the deleted `matchAndRewrite` emission bodies, including the
  non-silent `verifyFullOrSafeReadVRegChunks` the masked_load and static
  expand_load paths ran; the drive patterns are thin adapters over them.  The
  declaration/procedure boundary (design 8.3) is respected: the TD data is the
  key/guard/call step, the emission stays in the procedure library.

## 5. Deleted hand-written branches

| deleted symbol | anchor @1bc8bed1f | replaced by |
|---|---|---|
| `OneToNVMIMaskedLoadOpPattern` (whole pattern) | P2:13-102 | `lowerMaskedLoadParts` + `OneToNVMIRuleMaskedLoadOpPattern` -> `R_MLOAD_C` |
| `OneToNVMIGatherOpPattern` (whole pattern) | P2:104-192 | `lowerGatherParts` + `OneToNVMIRuleGatherOpPattern` -> `R_GATHER_C` |
| `OneToNVMIExpandLoadOpPattern` (whole pattern) | P2:194-367 | `lowerExpandLoadParts` + `OneToNVMIRuleExpandLoadOpPattern` -> `R_EXPAND_C` |

Unlike the dense load/store residuals, there is no residual fall-through for
these three ops: the shape preflight rejects every out-of-class shape before
conversion, so the rule pattern is the sole emitter.  The shape preflight
(`checkSupportedMaskedLoadShape` / `checkSupportedGatherShape` /
`checkSupportedExpandLoadShape`) and the `enable-stable-gather-masked-load`
diagnostic are deliberately untouched and remain the sole diagnostic source, so
every rejection text is unchanged.

## 6. Verification

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new` RUN argv (617 files / 793 runs), oracle vs new, oracle/new `libPTOASCompiler.so` swapped in the build tree for the 67 `ptoas` cases | **793/793 identical** (rc+stdout+stderr after tool/temp normalization); **0 deltas** |
| synthetic probes | 13 probes x 5 option sets (default, `load-safety=error`, `load-safety=warn`, `vmi-rule-emit=shadow`, `enable-stable-gather-masked-load`) covering masked_load f32/ui8, partial-tail accept, unaligned warn/remark, gather f32/16-bit/all-active, the lane-stride b16 gather edge, expand_load static/runtime and the rejection paths | **65 runs: 56 identical, 9 trace-only** (the new `[VMI-RE]` lines), **0 other deltas**; every rc and stdout identical |
| per-rule hit | `-vmi-to-vpto=vmi-rule-emit=shadow` | `R_MLOAD_C` hit (3 probes), `R_GATHER_C` hit (4 probes), `R_EXPAND_C` hit (2 probes + the 2 lit cases) |
| generated tables | `--check-cpp-rule-table` | **in sync** (cast + memory) |
| candidates / dispatch / coverage | `--check-candidates --check-dispatch` and `--check-coverage --phase P1` | 62 / 0 / 278 and 13 / 269; forwardRows=27, phaseMismatches=0, reverseRules=62 (unchanged) |
| shadow S1 | `--shadow-run` | bound 288/288, emittable 288/288, cases 95/95, L1/L2/L3 1.0 |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103 |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | entries=38, **380/380** identical, deterministic |
| handwritten emit | `--check-no-handwritten-emit --phase P4 --registry-dump` | scopeOps=15, **H_op=2, H_sym=2** (section 7) |
| lit/vmi_new | `llvm-lit -s -j 64 vmi_new` | **617 / 567 / 50**; 50-name fail set **name-identical** to the pre-change baseline and a strict subset of the recorded 567/50/52 set (the two extras are order/timing-flaky, section 6.1) |
| lit/vpto | `llvm-lit -s -j 32 vpto` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0, warnings=0** |

### 6.1 Pre-existing nondeterminism

The recorded 2b/2e/2f baseline `617 / 565 / 52` and this session's
`617 / 567 / 50` differ by exactly two names,
`vmi_integer_reductions_i8_invalid.pto` and
`vmi_ptodsl_vunzip_vzip_validation.pto`, which pass in this session's
pre-change baseline and in the post-change run.  Running each of the two extras
and the known `vmi_reduction_element_types.pto` (vcadd/vcmax) and
`vmi_vcvt_fptosi_new_paths_invalid.pto` (vcvt) tests in isolation gives 15/15
passes for all four, so the fail-set variation is a parallel-run environment
artifact (the `-j 64` suite) and not caused by the migrated ops.  The
acceptance evidence is the **name-identical** comparison against this session's
own pre-change baseline, which holds, plus the 793/793 RUN-argv byte diff.

## 7. H_op / H_sym

| phase | scope ops | H_op | H_sym | residual |
|---|---:|---:|---|---|
| P1 | 9 | 0 | 0 | none |
| P4 | 15 | **2** | **2** | `OneToNVMILoadOpPattern`, `OneToNVMIStoreOpPattern` |

The three new scope entries report no symbol, no registration and a present
generated drive entry, so they contribute **0** to `H_op`/`H_sym`; the metric
stays at the honest 2/2 owned by the dense load/store residuals.  Six
`lowerRule_<RuleId>` cast entries still report their pre-existing template
literal when a registry dump is supplied; that wording is out of this change's
scope (2f section 8).

## 8. Follow-up batching and P2 residual

| sub-batch | form | frozen occ | axes still to model |
|---|---|---:|---|
| 4 | group_load / group_store / group_broadcast_load | 1 / 31 / 4 | group / stride shape axes |
| 5 | stride_* / scatter / interleave_store / compress_store / deinterleave_load | 0 | corpus re-freeze, mask/predicate shapes |
| -- | masked_store | 20 | shared predicate procedures; not part of this sub-batch |

The P2 memory class remaining after this change: `masked_store`, `group_load`,
`group_store`, `group_broadcast_load`, `stride_load`, `stride_store`,
`scatter`, `interleave_store`, `compress_store`, `deinterleave_load`, plus
the two registered dense load/store residual fall-through classes
(load: address-illegal lane-stride/deinterleaved/footprint/read-safety; store:
address-illegal and diagnostic).  Removing those two residual classes would
require the rule patterns to absorb the address-illegal / diagnostic path, a
design change beyond this sub-batch.

## 9. Open items

- The Python memory shadow scope (interp/`shadow.py`) is still cast-only, so
  this migration is evidenced by whole-module A/B plus synthetic probes, exactly
  as sub-batches 1, 2a, 2b, 2c+2d, 2e and 2f.  No Python procedure entry or
  step-vocabulary extension is required: the memory rules feed only the
  generated C++ table.
- The `ptoas` CLI runs the compiler through the Python-embedded
  `libPTOASCompiler.so`; the A/B swapped the oracle/new artifact in the build
  tree so the 67 `ptoas` RUN files really exercised the migration.
- The pinned `docs/designs/rulebase-td-skeleton/VMICommon.td` /
  `VMICastConvertRules.td` skeleton is still not updated by the executable-rule
  additions; the source of truth remains `s1_rulebase.MEMORY_RULES`.
