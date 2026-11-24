<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# P1.0 / P1.a / P1.b status and blocking findings (evidence record)

Status: **BLOCKED** — the P1 hand-written-emit deletion cannot be made
byte-identical from the current TD data. No production code was changed; the
tree is clean at `0d9029a37` (only the pre-existing `.codex/CLAUDE.md` eol
noise is modified).

## Reproduced gates (authoritative tree, current build)

| Gate | Result |
|---|---|
| `--check-coverage --hand-rows .../hand-rows.pinned.json --phase P1` | exit 0 (forwardRows=27, phaseMismatches=0, reverseRules=62) |
| `--check-coverage ... --phase P2` | exit 0 (forwardRows=87) |
| `--check-candidates` | exit 0 (62 candidates, 278 probes, 0 duplicates/ties) |
| `--check-dispatch` | exit 0 (13 rules, 269 probes) |
| `--check-no-handwritten-emit --phase P1` | **exit 1** (H_op=10, H_sym unknown without --registry-dump) |
| `lit/vmi_new` | 617 discovered / 565 passed / 52 failed (S0 = 617/565/52) |
| `lit/vpto` | 630 discovered / 629 passed / 1 failed (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| `check_changed_code.py --base HEAD` | checked_files=0 errors=0 warnings=0 |

## Why P1.0 (interpreter + Gen B drive) is not a bounded rename

1. **Nothing exists to build on.** There is no `VMIRuleInterpreter.{h,cpp}`,
   no `lowerRule_<RuleId>`, no `VMIRuleLoweringDispatch.gen.inc`, and no
   generator mode in `tools/vmi-rulegen`. The whole P1.0 prerequisite
   (design doc 8.2) is greenfield.
2. **The TD emit vocabulary cannot express the real IR.** `VMICommon.td`
   defines 16 emit steps (`E_CvtEven/Odd/P0..P3/NoPart, E_Vor, E_Bitcast,
   E_Vintlv, E_Vdintlv, E_ZUnpack, E_SUnpack, E_Pack, E_PsetAll,
   E_VstsPk32`); there is **no `vdup` step**. The P1 rule
   `R_XF_BF16_F32_CC` (`VMICastConvertRules.td:194`) declares
   `emit = [E_Vintlv, E_Bitcast]` for bf16(C)->f32(C), but the actual
   emitter output for that key (`test/lit/vmi_new/vmi_to_vpto_bf16_pair_zero.pto`,
   `@bf16_to_f32_pair_128`, currently passing) is
   `pset_b16 PAT_ALL` -> `vdup 0.0:bf16` -> `vintlv(zero, src)` ->
   `vbitcast low` -> `vbitcast high`. The zero-fill `vdup` (priced, not in
   the free list) and the operand role `vintlv(src0=zero, src1=source)` are
   both absent from the rule.
3. **The same rule key emits two different sequences.** For same-layout
   f32->bf16 narrowing, `VMIToVPTOPatternInternals10.cpp:1115-1124` chooses
   between a `vcvt` sequence and a `vbitcast + vdintlv + vdup` sequence
   from `enableVmiFastmath && rounding=="Z" && saturate=="NOSAT"`. The TOGGLE
   is a pass option (`include/PTO/Transforms/Passes.td:1341`,
   `-vmi-to-vpto=vmi-fastmath`) and is not represented by any TD field, guard,
   or rule key. `R_TF_BF16_F32_CC` (`VMICastConvertRules.td:886`) also
   declares `[E_Vintlv, E_Bitcast]` (an interleave) for a narrowing path that
   actually emits `vdintlv`.
4. **Mask, store and address steps are outside the rule.** Real P1 outputs
   carry shape-dependent seeds (`pset_b16 "PAT_VL64"` vs `"PAT_ALL"`) and
   group-slot paths carry `castptr/arith.addi/vsts{dist=...}/vpack`
   (`test/lit/vmi_new/vmi_to_vpto_integer_casts.pto`), none of which appear in
   the corresponding `emit` lists. Design doc 8.2 assigns these to the shared
   procedure library, but that library does not exist and would have to
   re-derive exactly the branch predicates
   (`tryLowerDenseLaneStrideExtF`, `tryLowerPackedLaneStride2ExtF`,
   `tryLowerSameLayoutBF16PairExtF`, `tryLowerSpineCompositeWidening`,
   `lowerGenericExtF`, ... at P10:368-507) that currently make the decision.
5. **No golden oracle exists.** Design doc 7.2 makes P0's frozen
   `test/lit/vmi_new/rulebase/golden/<RuleId>.pto` the only independent
   `E_equiv` oracle; that directory does not exist. `baseline/` carries only
   the lit fail-set and result JSON, not the assign/lower IR corpus, so
   "byte-identical to the recorded baseline" has no in-tree reference either.
6. **Scale.** The P1 owner TUs are \~3700 lines of hand-written emission
   (Internals6 extsi/trunci/fptosi/fptoui/sitofp/bitcast = 632+1436,
   Internals10 extf/truncf = 1639, plus `VMILowerUnifiedToLegacy.cpp:319`
   `lowerVCvt` and the if-chain at :1166-1229), all of which §7.5 requires the
   interpreter to reproduce byte-for-byte.

## Conclusion

P1.0/P1.a/P1.b are not implementable as a behavior-preserving mechanism swap on
the current skeleton. The TD schema must first gain the missing step vocabulary
(at minimum `vdup`) and the facts that select the real paths (mask
granularity/pattern, packed result views, zero-fill operand roles, result
ordering, the fastmath axis), i.e. the "shared procedure library" of §8.2 must
be built. Until then, `--check-no-handwritten-emit --phase P1` cannot be made
0 without changing behavior or gaming the symbol scan, both of which are
explicitly forbidden. Per the task's escape clause this is reported as a design
problem rather than forced.
