<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P2 sub-batch 2f: bounded-block load and deinterleaved=4 store findings

> Status: **landed and measured**.  Two remaining dense memory forms are migrated
> to the rulebase in one change: the `pto.vmi.load` bounded-block / scalar BRC
> form (L2, `pto.vsldb` or `pto.vlds dist = "BRC_B{8,16,32}"`) and the
> `pto.vmi.store` deinterleaved=4 token (which the residual already routed
> through the contiguous layout conversion).  The memory rule rows
> `R_LOAD_B` (first memory variant key, `bounded`) and `R_STORE_D4`, the
> shared `lowerBoundedBlockLoadParts` procedure, the highest-benefit
> `OneToNVMIRuleLoadBoundedOpPattern` and the `StoreContiguous` route in the
> deinterleaved store pattern are landed, the residual bounded emission is
> deleted, and every replayed RUN argv is byte-identical to the pre-deletion
> build, rejection paths included.  The templates are
> [P2-subbatch2a-load-lane-stride-findings.md](P2-subbatch2a-load-lane-stride-findings.md),
> [P2-subbatch2b-store-lane-stride-findings.md](P2-subbatch2b-store-lane-stride-findings.md),
> [P2-subbatch2cd-deinterleaved-pair-findings.md](P2-subbatch2cd-deinterleaved-pair-findings.md)
> and [P2-subbatch2e-dense-contiguous-findings.md](P2-subbatch2e-dense-contiguous-findings.md);
> the P2 scope plan is
> [P2-memory-inventory-and-charter.md](P2-memory-inventory-and-charter.md).

## 1. Authoritative tree and change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `19b42bf0b` (the 2e commit).
- Pre-deletion oracle: the `19b42bf0b` build of `pto-test-opt` (md5
  `a27da389eb4c56de3a220a9b6d27b11e`) and of the Python-embedded compiler
  `libPTOASCompiler.so` (md5 `ffb34694aa348f979a89d536c2ae125a`), both
  captured before the edits.  Post-change binaries: `pto-test-opt`
  `524386cfeccc00fa1e9239d3cb4dbb73`, `libPTOASCompiler.so`
  `24c4a818341b9d5473dadbfb6130efb4`.
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the `MemRule.variant`
    field, `R_LOAD_B` and `R_STORE_D4` rows, the variant-aware
    `match_memory_rule`, and the generated-table variant column.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the
    `VMIRuleMemDecl.variant` field, the variant-aware `findMemoryRule`, the
    `lowerBoundedBlockLoadParts` forward declaration, the
    `OneToNVMIRuleLoadBoundedOpPattern` drive pattern, the contiguous load
    decline removal and the deinterleaved store d4 `StoreContiguous` route.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals1.cpp` -- the shared
    `lowerBoundedBlockLoadParts` procedure; the residual
    `OneToNVMILoadOpPattern::lowerBoundedBlock` emission is deleted and the
    residual keeps only the predicate as a no-fall-through guard.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the bounded
    rule pattern registration.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` -- the
    `pto.vmi.load` / `pto.vmi.store` scope entries.

## 2. Form inventory (measured at 19b42bf0b)

**Frozen corpus** = the golden bind IR
(`shadow/golden/*/bind.*.generic.mlir`).  The 45 contiguous-unit loads all hit
`R_LOAD_C`; five of them have `getVMIContiguousLoadBlockCount > 0` but select
the dense form because their effective address is provably 32-byte aligned with
a permissive load-safety policy (f16 x2, i32 x1, ui16/u32) or not provably
aligned at all (f8 x1), so the bounded branch never pre-empts them and
`R_LOAD_B` has **0** frozen hits.  The d4 store population is 1 (f32), and it is
the only `R_STORE_D4` frozen hit; `R_STORE_D2` covers the other 14.

The bounded form is exercised by the lit corpus instead
(`vmi_to_vpto_short_vector_load.pto`: `block_ui8_8`, `block_ui8_32`,
`block_f16_16`, `block_f32_8`, `scalar_f32`; `vmi_short_load_alignment.pto`:
`dynamic_aligned_offset`, `combined_effective_alignment`) and by synthetic
probes.

**Load L2 axes** (deleted `lowerBoundedBlock`, P1:413-460@19b42bf0b):

| # | axis | source | effect |
|---|---|---|---|
| A1 | result layout contiguous / lane stride 1 | `VMILayoutAttr::isContiguous` | the shared `c` token |
| A2 | load-safety policy (G04) | `VMILoadSafetyPolicy` | `denseOverReadAccepted` retires the bounded form for a permissive mode |
| A3 | contiguous block count (G07) | `getVMIContiguousLoadBlockCount` | bounded form needs `blockCount > 0` |
| A4 | 32B alignment (G06) | `isKnownAddressAligned` | multi-element block read needs a 32B-aligned address |
| A5 | scalar arity | `resultVMIType.getElementCount() == 1` | scalar BRC needs only element alignment |
| A6 | single-result arity | `resultTypes.size()` | `vsldb`/BRC need one physical part |
| A7 | pointer source | `isa<PtrType>` | memref sources keep the dense stream |

**Store d4 axes**:

| # | axis | source | effect |
|---|---|---|---|
| B1 | value layout `deinterleaved`, factor 4 | `getVMIRuleLayoutToken` = `d4` | key membership |
| B2 | physical plan | shared `buildStorePhysicalPlan` | same gate as S2/S3 |
| B3 | emission | `lowerDenseContiguousStoreParts` | the layout conversion the residual fall-through already used |

## 3. Sub-batch selection and order

**2f1 (store d4) is the smaller half**: the token was already routed through the
contiguous procedure, so it only needed a rule row and a procedure-driven branch
in the existing deinterleaved store pattern.  **2f2 (load L2) followed** because
it needed the first memory variant key, a new shared procedure and the highest
rule benefit to pre-empt the contiguous rule.  Both landed in one change because
they share the "last dense memory form" boundary and the manifest entries land
with them.

## 4. Rule, plan and fact

    {"R_LOAD_B",  VMIRuleOpClass::Load,  "c",  "LoadBoundedBlock", "bounded"},
    {"R_STORE_D4", VMIRuleOpClass::Store, "d4*", "StoreContiguous", ""},

- **Plan**: one `call:LoadBoundedBlock` / `call:StoreContiguous` step.  The
  shadow trace prints
  `[VMI-RE] ... rule=R_LOAD_B var=bounded status=hit` (likewise
  `R_STORE_D4 var=`).
- **Fact**: `R_LOAD_B` reuses `loadUsesBoundedBlock`
  (`getVMIContiguousLoadBlockCount` + `isKnownAddressAligned` + element width +
  `load-safety`), the exact predicate the deleted branch evaluated;
  `R_STORE_D4` reuses `getStoreDeinterleavedIntlvDistToken` and the shared
  `buildStorePhysicalPlan` gate.
- **Variant key (schema extension).**  The bounded load shares the contiguous
  unit-stride token `c` with `R_LOAD_C`, so the memory table gains a
  `variant` column (the A0 `c.2` `Variant` analogue); empty is the static
  layout key and `bounded` selects `R_LOAD_B`.  This is the first memory
  rule whose key is not a layout token alone, exactly the G04/G07 variant the
  charter section 3.2 anticipated.
- **Procedure**: `lowerBoundedBlockLoadParts` (VMIToVPTOPatternInternals1.cpp)
  is the byte-for-byte extraction of the deleted emission half; `R_STORE_D4`
  calls the already-shared `lowerDenseContiguousStoreParts`.  No new step
  vocabulary is added; `call` + `part` (sub-batch 1) covers both.

## 5. The bounded gate and the no-fall-through

The residual ran `lowerBoundedBlock` before its physical plan and returned its
result directly, so a bounded shape never reached the dense contiguous form,
even when the bounded emission failed.  The migration reproduces that:

- The **bounded rule** carries `PatternBenefit(3)` (higher than the other
  memory rules' 2) and guards on the exact `loadUsesBoundedBlock` predicate, so
  every bounded shape is claimed before the contiguous rule.
- The **contiguous rule** no longer declines for the bounded half (the 2e
  `loadUsesBoundedBlock` gate is removed from it).
- The **residual** keeps the predicate only as a no-fall-through guard: when it
  holds and the rule pattern has already declined or failed (its IR is rolled
  back), the residual rejects rather than over-reading through the dense path,
  which the deleted branch never did.

The store d4 route reads the bound rule's `procedure`: a `StoreContiguous` row
(`R_STORE_D4`) emits the contiguous layout conversion, a `StoreDeinterleaved`
row (`R_STORE_D2`) keeps the direct `vstsx2 INTLV` emission.

## 6. Deleted hand-written branches

| deleted symbol | anchor @19b42bf0b | replaced by |
|---|---|---|
| `OneToNVMILoadOpPattern::lowerBoundedBlock` (emission half) | P1:413-460 | `lowerBoundedBlockLoadParts` + `OneToNVMIRuleLoadBoundedOpPattern` -> `R_LOAD_B` |
| `OneToNVMIRuleLoadContiguousOpPattern` bounded decline | Emitter:3803-3812 | the `R_LOAD_B` benefit-3 pre-emption |

The store d4 form had no separate hand-written branch: the residual's
`lowerByPhysicalPlan` already returned false from `lowerDeinterleavedStoreParts`
for factor 4 and emitted `lowerDenseContiguousStoreParts`.  The rule table now
owns that token; the residual path stays as the diagnostic fall-through and is
byte-identical when taken.

The residual `OneToNVMILoadOpPattern` keeps the address-illegal lane-stride /
deinterleaved / footprint / read-safety fall-throughs and the diagnostic role;
the residual `OneToNVMIStoreOpPattern` likewise.  Both decline silently in the
rule patterns (benefit 2) and stay registered as the sole diagnostic source.

## 7. Verification

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new` RUN argv (617 files / 793 runs), oracle vs new, oracle/new `libPTOASCompiler.so` swapped in the build tree | **793/793 identical** (rc+stdout+stderr after tool/temp normalization); **0 deltas**, so no pre-existing nondeterministic case fired this round |
| synthetic probes | 8 probes x option sets (default, `load-safety=error`, `load-safety=warn`, `load-safety=policy`): `vmi_to_vpto_short_vector_load`, `vmi_short_load_alignment`, `vmi_short_load_alignment_invalid` (rejection), and the frozen `vmi_to_vpto_e2e_widen_add_store` d4 bind | **8/8 byte-identical** (rc+stdout+stderr) |
| per-rule hit | `-vmi-to-vpto=vmi-rule-emit=shadow` | `rule=R_LOAD_B var=bounded status=hit` (7 lit hits); `rule=R_STORE_D4 status=hit` (1 frozen hit) |
| per-rule coverage | rule trace over the 105 frozen bind modules | `R_LOAD_B` **0** (the 5 block-count loads stay dense), `R_STORE_D4` **1/1** frozen d4 store; `R_LOAD_C` 45, `R_STORE_C` 10, `R_LOAD_D2` 6, `R_STORE_D2` 14 unchanged |
| generated tables | `--check-cpp-rule-table` | **in sync** (cast + memory) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| shadow S1 | `--shadow-run` | bound 288/288, emittable 288/288, cases 95/95, L1/L2/L3 1.0 |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103 |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | entries=38, **380/380** identical, deterministic |
| handwritten emit | `--check-no-handwritten-emit --phase P4 --registry-dump` | scopeOps=12, **H_op=2, H_sym=2** (section 8) |
| lit/vmi_new | `llvm-lit -s -j 64 vmi_new` | **617 / 565 / 52**; 52-name fail set **name-identical** to the 2b baseline |
| lit/vpto | `llvm-lit -s -j 32 vpto` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0, warnings=0** |

## 8. H_op / H_sym

| phase | scope ops | H_op | H_sym | residual |
|---|---:|---:|---|---|
| P1 | 9 | 0 | 0 | none |
| P4 | 12 | **2** | **2** | `OneToNVMILoadOpPattern`, `OneToNVMIStoreOpPattern` |

The manifest scope now carries `pto.vmi.load` / `pto.vmi.store` with their
residual pattern classes as the forbidden symbol and the generated bounded /
deinterleaved drive entries as the required entry.  The metric is **honest, not
relaxed**: the form branches are all migrated, but the two residual pattern
classes stay registered as the sole address-illegal / diagnostic fall-through,
so `H_op=2` / `H_sym=2` (the design target `0/0` is not reachable while the
residual is the diagnostic source).  The cast entries report their pre-existing
`lowerRule_<RuleId>` template literal when a registry dump is supplied; that
drive-entry wording is out of this change's scope.

## 9. Follow-up batching

| sub-batch | form | frozen occ | axes still to model |
|---|---|---:|---|
| 3 | masked_load / gather / expand_load | 0 / 0 / 0 | static/all-active mask facts, stable-gather policy |
| 4 | group_load / group_store / group_broadcast_load | 1 / 31 / 4 | group / stride shape axes |
| 5 | stride_* / scatter / interleave_store / compress_store / deinterleave_load | 0 | corpus re-freeze |

The dense `pto.vmi.load` / `pto.vmi.store` **forms** are complete
(L1-L4 / S1-S3 + d4).  Removing the two residual fall-through classes would need
the rule patterns to absorb the address-illegal / diagnostic path, i.e. a design
change beyond this sub-batch; it is reported, not hidden.

## 10. Open items

- The Python memory shadow scope (interp/`shadow.py`) is still cast-only, so
  this migration is evidenced by whole-module A/B plus synthetic probes, exactly
  as sub-batches 1, 2a, 2b, 2c+2d and 2e.
- The `ptoas` CLI runs the compiler through the Python-embedded
  `libPTOASCompiler.so`; the A/B swapped the oracle/new artifact in the build
  tree so the `ptoas` RUN argv really exercised the migration.
- The pinned `docs/designs/rulebase-td-skeleton/VMICommon.td` /
  `VMICastConvertRules.td` skeleton is still not updated by the executable-rule
  additions; the source of truth remains `s1_rulebase.MEMORY_RULES`.
