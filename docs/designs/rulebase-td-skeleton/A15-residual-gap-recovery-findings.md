<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase A-15 residual-key recovery findings

> Status: **landed and measured**.  The five cast keys the A-6 part (b)
> migration left unkeyed (A-7/A-8/A-9 gaps) are adjudicated against a
> pre-migration build: four recover byte-identically and are keyed; the fifth
> stays a finding.  Three behaviour-neutral tightenings are applied.

- Authoritative tree: `.work/upstream-port/workspaces/port-upgrade-recon`,
  branch `feature/vmi-layout-solver-cost-rework`, base `cefc14d2f` (A-14).
- Related migrations: A-7 `c0d70faea` (trunci), A-8 `81d27ae58` (extui),
  A-9 `1f9c07f37` (extsi); pre-migration parents `27e715237`, `c0d70faea`,
  `81d27ae58`.
- Probes and oracle outputs: `~/ptmp/residual_inventory/probes/` and
  `~/ptmp/residual_inventory/oracle_pre_migration/`.

## 1. Pre-migration adjudication (read-only)

Each gap probe was replayed with the `pto-test-opt` built at the parent of the
migration that removed the op's hand-written emitter, in
`-vmi-to-vpto=vmi-rule-emit=shadow` mode; the lowered module is the oracle.

| key | probe | pre-migration commit | exit | verdict |
|---|---|---|---:|---|
| `R_XU_8_16_D2_D4` | p1 extui 8->16 d(2)->d(4) | `c0d70faea` (pre-A-8) | 0 | (i) recoverable |
| `R_XU_8_32_LS2_D2` | p2 extui 8->32 ls(2)->d(2) | `c0d70faea` (pre-A-8) | 0 | (i) recoverable |
| `R_XI_8_16_D2_D4` | p7 extsi 8->16 d(2)->d(4) | `81d27ae58` (pre-A-9) | 0 | (i) recoverable |
| `R_XI_8_32_LS2_D2` | p11 extsi 8->32 ls(2)->d(2) | `81d27ae58` (pre-A-9) | 0 | (i) recoverable |
| `R_TI_16_8_D4_D2` | p10 trunci 16->8 d(4)->d(2) | `27e715237` (pre-A-7) | 1 | (ii) finding |

`R_XU_8_32_LS2_D2` / `R_XI_8_32_LS2_D2` use the pre-A-8
`getExtensionPartPlan` `stridedPackedPlan` branch
(`VMIToVPTOPatternInternals6.cpp:170-179` at `c0d70faea`): a contiguous lane
stride 2 source with a deinterleaved dense-split result keeps only the even
sub-lanes, so the part list is `{P0,P2}` and one result part per source chunk.
The 2x `d(2)->d(4)` rows use the ordinary `EVEN/ODD` factor list.

## 2. Recovered rules (byte-identical to the oracle)

Four rules are declared in `s1_rulebase.S1_RULES`, mirrored in the C++ table,
and routed through the existing dense factor plans:

| rule | plan | oracle build |
|---|---|---|
| `R_XU_8_16_D2_D4` | `evalExtUIFactor` / `_eval_ext_ui_factor` | pre-A-8 |
| `R_XU_8_32_LS2_D2` | `evalExtUIFactor` / `_eval_ext_ui_factor` | pre-A-8 |
| `R_XI_8_16_D2_D4` | `evalExtSIFactor` / `_eval_ext_si_factor` | pre-A-9 |
| `R_XI_8_32_LS2_D2` | `evalExtSIFactor` / `_eval_ext_si_factor` | pre-A-9 |

`VMIRuleEmitter::extFactorParts` (and the Python
`fact_ext_ui_factor_part_list` / `fact_ext_si_factor_part_list`) now computes
the layout-aware `getExtensionPartPlan` list: `EVEN/ODD` for a 2x relation,
`P0..P3` for a 4x relation with one result part per source chunk, and the
`{P0,P2}` strided packed pair for a 4x relation whose contiguous lane stride 2
source feeds a deinterleaved dense split.  The two `d(2)->d(4)` rules reuse the
unchanged 2x branch, so no existing rule's plan changes.

Verification: each probe reports `status=hit` on its new rule and the whole
lowered module is byte-identical to the oracle (`grep -v VMI-RE` diff is
empty).  The pre-A-7 `R_XU_16_32_D2_D4` control probe likewise reproduces the
hand-written IR, validating the shared 2x plan.

## 3. Finding: `R_TI_16_8_D4_D2` is not recoverable

`pto.vmi.trunci` 16->8 `d(4)->d(2)` is admitted by
`getTruncISupport` (`VMILayoutSupportQueryHelpers.inc:251-265`) but no rule was
declared; the A-7 migration deleted the hand-written
`OneToNVMITruncIOpPattern` without keying this row.  The pre-migration
hand-written route did **not** lower it either: at `27e715237` the probe fails
in `pto.vcvt` verification with `unsupported vcvt source/result element type
pair` (an `i16 -> i8` part conversion), for both `saturate = "SAT"` and
`"NOSAT"` (`lib/PTO/IR/VPTO/vcvt/VPTOVcvt.cpp:74-80`, `lookupVcvtContract`).
It is therefore a predicate-admits / implementation-cannot-produce residual,
recorded rather than keyed.  No behaviour is changed for it.

## 4. Behaviour-neutral tightenings

1. `isBF16SameLayoutCastPair` now rejects a deinterleaved factor outside
   `{2,4}` (`VMILayoutSupportBF16.cpp:45-52`).  The layout verifier already
   enforces exactly that bound (`lib/PTO/IR/VMI/VMIHelpers.cpp:312-317`, lit
   `vmi_layout_factor_invalid.pto`), so no shape changes reachability; the
   predicate is simply self-contained.  Reachable key set: unchanged.
2. `R_TF_32_16_D4_C` is keyed `BF16F32` instead of the accepting `Float`
   (`s1_rulebase.py`).  The 32->16 `d(4)->c()` pair is only admitted for a bf16
   result (`isDeinterleaved4ToContiguousBF16CastPair`,
   `VMILayoutSupportBF16.cpp:84-99`); the plain `f16` result is rejected with
   `VMI-UNSUPPORTED`.  The bf16 probe still reports `status=hit` on this rule
   and the lowered module is byte-identical before/after.  Reachable key set:
   the `f32->f16 d(4)->c()` Float key is removed, the `f32->bf16` BF16F32 key
   is made explicit.  The only shadow-report delta is the
   `vmi_to_vpto_truncf_unsupported_shape_invalid.pto` coverage-probe entry
   moving from bound/visible to no-s1-rule/latent (`latent_functions` 0 -> 1);
   every acceptance row (288/288, 36/36, 380/380) is unchanged.
3. `R_XF_8_16_C_D2` / `R_XF_8_16_LS2_C` are annotated as latent.  An f8/hif8
   source with a non-f32 float result has no packed class
   (`getVMIRulePackedClass` returns `Other`), so `match_rule` / `findS1Rule`
   reject the key before comparing any rule and the two rows can never bind.
   They are kept (not deleted) because their plan dispatch is declared next to
   them; no reachable key uses either row.  Reachable key set: unchanged.

4. The deinterleaved / block-deinterleaved Layer-2 token now carries
   `lane_stride` when it is not 1 (`getVMIRuleLayoutToken`,
   `s1_rulebase.layout_name`).  Previously a single `d{factor}` key covered
   both the unit-stride and the strided lane maps while the BF16-pair plans
   ignore the stride.  The only reachable non-unit deinterleaved cast shapes
   are the same-layout BF16 pairs (`isBF16SameLayoutCastPair` admits lane
   strides 1/2/4); with the finer token they no longer bind a rule and fall
   back to the still-registered `tryLowerSameLayoutBF16PairExtF` /
   `...Narrowing`, whose finite vintlv/vbitcast sequence is exactly the source
   of the rule plans.  The IR is byte-identical (probes `d(2),lane_stride=2`
   and `d(2),lane_stride=4`).  The integer and non-BF16 extf/truncf `d+ls`
   shapes are rejected by the query helpers (`VMI-UNSUPPORTED`), and the
   unit-stride `d2`/`d4` keys are unchanged, so no other key moves.
   Reachable key set: new unkeyed `d{factor}ls{stride}` /
   `bd{factor}ls{stride}` keys appear; every existing key is unchanged.

## 5. A-14 section 3.3 correction

The earlier residual description is corrected in
[A14](A14-final-scope-and-open-items.md) section 3.3: the extf residual is the
spine composite widening rows (`tryLowerSpineCompositeWidening`,
`VMIToVPTOPatternInternals10.cpp:290-347`), not `gs1/gs2/gs4/gs16/d8` (the
`gs*` wildcard owns every group-slot anchor, `gs16` is not a BF16-pair shape,
and `d8` is not constructible); the truncf residual is the 8-bit group-slot
narrowing (`lowerGroupSlotTrunc`, `...:1062-1107`) and the 16->8 `d(4)->d(2)`
pair (`lowerGenericTruncNarrowing`, `...:1290-1360`), not the 16-bit `gs*`
keys (`R_TF_32_16_GS` owns them).

## 6. Acceptance

| Gate | Command | Result |
|---|---|---|
| unit / plan | `--shadow-run` | bound **288/288**, emittable **288/288**, cases 95/95, L1/L2/L3 **103/103** |
| rule emit | `--shadow-rule-emit` | **36/36** modules byte-identical, **103/103** functions, L1/L2 97/103 |
| byte diff, N=10 | `--shadow-byte-diff --runs 10` | **380/380** observations, deterministic |
| frozen corpus | committed `shadow/golden/**` | replayed by the three gates; corpus not re-frozen |
| generated table | `--check-cpp-rule-table` | in sync (100 rules) |
| candidates / dispatch / coverage | `--check-candidates --check-dispatch --check-coverage` | 62 / 13 / 27 TD rows (the pinned TD skeleton is unchanged) |
| handwritten emit | `--check-no-handwritten-emit --phase P1` | `H_op=3` (unchanged) |
| lit/vmi_new | `llvm-lit -s -j 32 test/lit/vmi_new` | 617 / 565 / 52; failure set == `baseline/four_arm_verdict.result.json` DP (`only_in_now = only_in_base = []`) |
| lit/vpto | `llvm-lit -s -j 16 test/lit/vpto` | 630 / 629 / 1 |
| e2e kernel md5 | `run_host_vpto_validation.sh` | `5603aabaa5f8d5904066a4b8af79bfe5` / `d4fc02e38f41996277e8a823b69d058a` (cases absent from this worktree; md5s reproduce the A-3..A-14 record) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0, warnings=0** |

## 7. Open items

- The migration-manifest `pto.vmi.vcvt` entry is still unscoped (A-14 section
  5): it must be re-scoped or removed when the manifest is next edited.
- The pinned `docs/designs/rulebase-td-skeleton/VMICastConvertRules.td`
  skeleton is not updated by the A-7..A-15 rule additions; the executable
  source of truth remains `s1_rulebase.S1_RULES` (A-14 section 2.2).
