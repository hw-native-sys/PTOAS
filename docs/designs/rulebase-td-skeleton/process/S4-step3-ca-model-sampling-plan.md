<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# S4 step 3 (companion): CA-model sampling plan for the 19 handler families

Status: **plan only; the vectors land in a later batch.**  Authority:
[emit-expr-correctness-model.md](emit-expr-correctness-model.md) section 4.1 (the CA-model
oracle and its cost/coverage) and section 4.2 item 4 (the ">= 1 vector per handler family"
target).  This document fixes the family list, the judgment layer, the commands and the
acceptance criterion; it does not run the model.

## 1. Why a second, different oracle

The golden (companion
[S4-step3-golden-freeze-findings.md](S4-step3-golden-freeze-findings.md)) freezes the
*pre-switch legacy plan*.  It is strong for stability and blind to hardware truth: if the
legacy sequence is itself wrong, the golden freezes the wrong answer as the reference.  The
CA-model run is the only oracle in the stack that observes the emitted instructions execute
(correctness model section 7.1 item 1).  The two are layered, not redundant:

| layer | question | judged by |
|---|---|---|
| plan/IR | does the emitter produce the frozen legacy `(op, part, slots, numGroups)` signatures? | `--check-golden`, `--check-emit-steps`, lit |
| instruction | does the emitted sequence compute the mathematically correct result, with the declared mask width / ratio / part order? | CA model (this plan) |

A family is "sampled" only when both layers run on the same vector, so the CA verdict can be
tied back to a frozen golden path.

## 2. Harness: two tracks, one of them unconfirmed

The VMI cast rules lower to VPTO `pto.*` ops; the CA model in this repository is driven by
PTO-ISA style ST tests.  No VMI->CA harness is confirmed present, so the plan carries both
tracks and states which is which.

- **Track A (confirmed): ISA ST tests.**  Run from a PTO-ISA checkout with CANN sourced:
  `python3 tests/script/run_st.py -r sim -v a5 -t <testcase>`, then inspect
  `build/tests/st/<testcase>/core0.veccore0.{instr_log,ub.wr_log,ub.rd_log}.dump`.
  Choose the ST nearest the emitted op; where none exists, add one by copying the closest
  (`tcvt`, `tinterleave`, `tdeinterleave`, `tmov`, `tor`) and renaming suite, files and
  `CMakeLists.txt` target.  This track verifies the ISA instruction, not the VMI lowering.
- **Track B (to confirm): VMI-generated kernel under the op simulator.**  Compile the source
  `ptoas` emits for a vector and run it under `msprof op simulator` (see the
  `msprof-op-simulator-insight` skill) on A3 `dav_2201`/A5 as supported.  This is the only
  track that exercises the actual lowered sequence end to end; confirming the harness is a
  prerequisite the sampling batch must settle first (correctness model section 4.1 marks it
  "pending").

The per-family table names the nearest Track A target and the emitted ops the vector must
exercise; the batch decides the track per family once Track B is confirmed.

## 3. The 19 handler families (>= 1 vector each)

Handler ownership measured over the 57 TD declarations.  Representatives are frozen in the
golden, so each vector has a rule and variant to attribute its plan to.

| # | handler | rules | representative rule | variant | emitted ops on the longest frozen path | steps | nearest Track A ST |
|---|---|---|---|---|---|---|---|
| 1 | `evalExtUIGroupSlot` | 15 | `R_XU_8_16_GS_LEGACY_UU` | `""` | pset_b8 + vcvt EVEN x4 | 5 | `tcvt` |
| 2 | `evalLaneStrideSingleVcvt` | 7 | `R_TF_32_16_C_LS2` | `""` | pset_b32 + vcvt EVEN x4 | 5 | `tcvt` |
| 3 | `evalExtSIGroupSlot` | 5 | `R_XI_16_32_GS_LEGACY` | `""` | pset_b16 + vcvt EVEN x8 | 9 | `tcvt` (add zero-extend unpack) |
| 4 | `evalNarrowWithParts` | 4 | `R_TF_BF16X2_F4_D2_LS2` | `""` | pset_b16 + pset_b8 x2 + vbitcast x4 + vcvt P0/P2 x2 + vor x2 | 13 | `tcvt` + `tor` + byte check |
| 5 | `evalExtUIDenseLane` | 3 | `R_XU_16_32_LS2_C` | `""` | pset_b16 + vcvt EVEN x2 | 3 | `tcvt` |
| 6 | `evalGroupSlotTruncElementwise` | 3 | `R_TF_32_16_GS` | `""` | pset_b32 + vcvt EVEN x8 | 9 | `tcvt` |
| 7 | `evalTruncIGroupSlot` | 3 | `R_TI_16_8_GS_LANE` | `""` | pset_b16 + vcvt EVEN x2 | 3 | `tcvt` |
| 8 | `evalExtSIFactor` | 2 | `R_XI_16_32_D2_D4` | `""` | pset_b16 + vcvt EVEN x2 + vcvt ODD x2 (part-major) | 5 | `tcvt` |
| 9 | `evalGroupSlotBf16Reduce` | 2 | `R_TF_BF16_F32_GS_ELEM` | `gs_elementwise` | pset_b32 + vcvt EVEN x4 | 5 | `tcvt` + `trowsum`/`tpairreducesum` |
| 10 | `evalGroupSlotWiden` | 2 | `R_XF_16_32_GS` | `""` | pset_b16 + vcvt EVEN x8 | 9 | `tcvt` |
| 11 | `evalNarrowLaneStrideSingle` | 2 | `R_TF_BF16X2_F4_C_LS4` | `""` | pset_b16 + vbitcast x4 + vcvt P0 x4 | 9 | `tinterleave`/`tmov` + `tcvt` |
| 12 | `evalPackedWidenFactor` | 2 | `R_XF_8_32_C_D4` | `""` | pset_b8 + vcvt P0..P3 (part-major) | 5 | `tcvt` |
| 13 | `evalPackedWidenLaneStrideSingle` | 2 | `R_XF_8_32_LS4_C` | `""` | pset_b8 + vcvt P0 x8 | 9 | `tcvt` |
| 14 | `evalTruncIFactor` | 2 | `R_TI_32_16_D2_C` | `""` | pset_b32 + pset_b16 x2 + vcvt EVEN/ODD x2 + vor x2 | 8 | `tcvt` + `tor` |
| 15 | `evalBf16PairWidening` | 1 | `R_XF_BF16_F32_GS` | `""` | pset_b16 + vdup + vintlv + vbitcast | 4 | `tinterleave` + `tmov`/byte check |
| 16 | `evalBitcast` | 1 | `R_BC_WIDENING_C` | `""` | vbitcast x2 | 2 | `tmov` (byte check) |
| 17 | `evalExtSIDenseLane` | 1 | `R_XI_16_32_LS2_C` | `""` | pset_b16 + vcvt EVEN | 2 | `tcvt` |
| 18 | `evalNarrowWithVor` | 1 | `R_TF_32_16_D2_C` | `""` | pset_b32 + pset_b16 x2 + vcvt EVEN/ODD x2 + vor x2 | 9 | `tcvt` + `tor` |
| 19 | `evalSameWidth` | 1 | `R_TF_16_16_CC` | `""` | pset_b16 + vcvt | 2 | `tcvt` |

The 4 tool-only wildcard defs are outside the 57, but they are real runtime rules and add a
20th handler, `evalFpToSiSameWidth` (`R_FPI_16_16_SAMEWIDTH`,
`R_FPI_32_32_SAMEWIDTH`); the sampling batch should add one vector for it as well
(`tcvt`).

## 4. Sampling matrix

Each family's single required vector is the *base* cell; the batch expands one or two
dimensions per family, chosen so the family's distinguishing axis is covered at least once:

- mask width: 8 / 16 / 32 (the `Pset` source width);
- ratio: 2 / 4 (the packed/factor families 4, 8, 11, 12, 13, 14);
- lane stride: 1 / 2 / 4 (the LS rules 2, 5, 11, 13, 17);
- part order: part-major (`EVEN`/`ODD` over source chunks) for 8, 12 and the
  `evalExtSIFactor` family — the `R_XI_16_32_D2_D4` shape the correctness model treats as
  the slot-order critical case;
- group slots: `slots` in {1, 2} and `numGroups` > 1 for the GS families (1, 3, 6, 9, 10,
  15), so the group-slot facts frozen in the golden are exercised.

Every vector is small (one tile, one function) so a failure localizes to the instruction.

## 5. Commands

```bash
# once per session
source /usr/local/Ascend/cann/set_env.sh
cd ~/pto-isa

# Track A: run the chosen ST test (or one google test case)
python3 tests/script/run_st.py -r sim -v a5 -t tcvt 2>&1 | tee logs/tcvt.log
python3 tests/script/run_st.py -r sim -v a5 -t tinterleave \
  -g "<TestSuite>.<case_name>" 2>&1 | tee logs/tinterleave.log

# pull the dumps the verdict is read from
mkdir -p logs/tcvt && cp build/tests/st/tcvt/core0.veccore0.*.dump logs/tcvt/
grep -E "RV_VLD|RV_VCVT|RV_VBITCAST|RV_VOR|RV_VST" \
  build/tests/st/tcvt/core0.veccore0.instr_log.dump | head -40
```

Byte-level result check for the no-numeric families (16, 19, 20): decode
`core0.veccore0.ub.wr_log.dump` and compare the written region with the input bits; numeric
families compare the decoded values against a NumPy reference within tolerance.  Track B,
once confirmed, replaces the `-t` target with the lowered kernel built from the source
`ptoas` emits and profiles it with `msprof op simulator`.

## 6. Acceptance criterion (per family)

1. the vector's rule is in the golden and its observed variant matches the frozen path, so
   the plan layer is anchored;
2. the CA run is green: the UB dump matches the reference (byte-identical for
   bitcast/unpack, within tolerance for numeric casts), and the mask width the log shows is
   the declared `Pset` width;
3. the family is recorded with the vector id, the rule/variant, the ST test and the log
   path.  A family with no green vector is a **gap**, not a pass.

Coverage target: **19/19 families** (plus the tool-only `evalFpToSiSameWidth`) with >= 1 green
vector each.  Effort and vector count remain open until Track B is confirmed; the track A
mapping above is the fallback that needs no new VMI harness.

## 7. What this does not do

- It does not freeze anything; the golden does that.
- It does not prove operand identity or slot -> `(part, source)`; the trace still lacks
  those fields (DEC-17).
- It does not certify the ISA is used as the spec intends; it checks the emitted sequence
  against mathematical references, which is weaker than an ISA conformance suite.
