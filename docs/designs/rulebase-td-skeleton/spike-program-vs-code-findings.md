<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

> **历史实验记录，非当前使用指南。** S1 cast rule emitter 与 spike bypass 已由 VMIPAT 迁移替代；本文保留当时的实验结果。`PTOAS_VMI_SPIKE_PROGRAM` 和 `vmi-spike-program` 已移除。`vmi-rule-emit=drive|shadow|steps` 兼容参数也已移除；当前使用 `-vmi-to-vpto`。处理 unified `pto.vmi.vcvt` 时须先运行 `vmi-lower-unified-to-legacy`，再进行 mask/layout assignment 和 VMIToVPTO；标准 ptoas 管线已采用该顺序。
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# A/B spike: data-plus-interpreter vs TD-embedded code

> Authority tree: .work/upstream-port/workspaces/port-upgrade-recon,
> branch feature/vmi-layout-solver-cost-rework, base 14c0dd705.
> Two real, executable rules: R_TF_16_8_D4_D2 (2x narrow) and
> R_TF_32_8_D4_C (4x narrow). Both already have a C++ emitter, so the
> existing implementation is the byte oracle.
>
> Commit: 3f404d68edb5692ad3edc92ed2a041cfd96b287a (implementation + this report).

## 1. What was built, and where

Both representations are BYPASSES. The default ptoas path is untouched: no
evalEmit branch, no Layer-1 file, no pto-tblgen backend and no CMake target was
changed. Every number below was measured on this tree after the change.

| item | path | role |
|---|---|---|
| A records | docs/designs/rulebase-td-skeleton/spike/VMISpikeRules.td | cell + part map/iterate + primitive body, TableGen |
| A interpreter + checks | tools/vmi-rulegen/vmi_rulegen/spike.py | derive ratio, interpret, 3 checks |
| B records | docs/designs/rulebase-td-skeleton/spike/VMISpikeRules.td | codeText C++ body in a TableGen string |
| B generator | tools/vmi-rulegen/vmi_rulegen/spike.py | wraps codeText verbatim, compiles, runs |
| switches | tools/vmi-rulegen/vmi_rulegen/cli.py | --spike-program, --spike-code, --spike-inject-error, --spike-oracle, --spike-report |
| tests | tools/vmi-rulegen/tests/test_spike.py | 8 focused tests |

Expression A: VMISpikeProgram declares op/srcBits/dstBits/srcLayout/dstLayout,
the part map and prologue/body primitive lists. The interpreter derives the
ratio from srcBits/dstBits (2 and 4 here) and never reads a stored ratio;
pset / vcvt / vor are the only primitives. Expression B: VMISpikeCode carries
the same two rules as a C++ function body using spike_pset/spike_vcvt/spike_vor;
the generator wraps the string unchanged and a driver compiles and runs it.

A check is 'declared==emitted' (A trace vs captured [VMI-RE] trace), 'cell
coverage' (part map size and 1:1 part use vs the derived ratio and the
referenced rule key) and 'cost sum' (sum of primitive dynamic costs: pset free,
vcvt and vor one each).

## 2. Three-way output equality (rc + IR + step trace)

Oracle captured with the built pto-test-opt in -vmi-to-vpto=vmi-rule-emit=shadow.
Probes: a synthetic direct-IR probe per rule (mirrors the A-16 d1 residual
probe), plus the in-tree existing case vmi_layout_rematerialize_relation.pto,
which reaches R_TF_32_8_D4_C in three functions through the
lower-unified/mask-granularity/layout-assignment/vmi-to-vpto pipeline.

| rule | case | rc | existing IR md5 | steps | A == B == oracle |
|---|---|---:|---|---:|---|
| R_TF_16_8_D4_D2 | synthetic d1 (f16 d4 -> f8E4M3FN d2) | 0 | feabb52bbbdc14e32c6f0bdd7c59c761 | 9 | yes |
| R_TF_32_8_D4_C | synthetic (f32 d4 -> f8E4M3FN c) | 0 | 9f9dcbd34f219d2e505704a0538815a0 | 9 | yes |
| R_TF_32_8_D4_C | vmi_layout_rematerialize_relation.pto (3 funcs) | 0 | 3a06b3e559252cb1d13ed527d58dce98 | 9 | yes |

The step lists are byte-identical, e.g. 16->8 is
pset_b16, (pset_b8, vcvt EVEN, vcvt ODD, vor) x2 and 32->8 is
pset_b32, pset_b8, vcvt P0,P1,P2,P3, vor x3. All three md5s were identical
before and after the change, and 32 generated .gen.inc plus pto-test-opt and
the ptoas core .so are md5-identical after a forced rule-table regeneration.

Lit (default path): 619 discovered / 567 passed / 52 failed. The 52 failure
NAMES are identical to the archived four-arm DP arm (617/565/52): diff against
four_arm_verdict.result.json DP is empty in both directions. The 2 extra tests
are new and pass. The 44-name lit-vmi_new-Tn.fails.txt is the Tn arm at pinned
commit 9e4e8b6ab, not the current gate. Build is green; check-candidates (127
candidates, 0 ties) and check-td-legality (28 families, 313+45 rows) are green.

## 3. Quantification

| metric | A (data + interpreter) | B (embedded code) |
|---|---:|---:|
| TD lines, shared schema | 31 | 5 |
| TD lines, two rule records | 26 (13/rule) | 26 (13/rule) |
| generated C++, both rules | 34 lines / 1480 B | 44 lines / 1121 B |
| generated C++, per rule | 24 lines / 907-971 B | 30-32 lines / 831-851 B |
| compile median of 5 (c++ -std=c++17 -O2 -c) | 0.356 s | 0.459 s |
| compile delta over headers-only baseline (0.170 s) | +0.186 s | +0.289 s |
| check feasibility | 3/3 | 0/3 |

Compile numbers are the full generated driver measured with GNU 13.3.0; the
baseline TU is the same includes with an empty main. B costs about 1.55x the
compile time of A although its artifact is smaller: embedded code is heavier
to compile per byte than a data table.

Check feasibility detail. A: declared==emitted = feasible (needs the captured
oracle), cell coverage = feasible, cost sum = feasible. B: all three are not
feasible - there is no declaration to compare against, the loop bounds and
vcvt parts are C++ literals with no tie to the rule key, and there is no
per-primitive cost metadata to sum without re-parsing the C++ that A keeps as
data. Running the compiled block is the only way to see what it emits.

## 4. Error injection (4x written as 2x)

The injected bug drops P2/P3 from R_TF_32_8_D4_C (two source parts missing).

| expression | caught at check time | caught at run time | notes |
|---|---|---|---|
| A | yes: 'partMap [EVEN, ODD] size 2 != ratio 4' and 'body vcvt count 2 != ratio 4'; cost 3 != 7 | trace != oracle | the cell check does NOT fire (the cell key is unchanged) |
| B | no: 0 static checks fire, it compiles cleanly | only if the compiled block is run against the oracle | for R_TF_16_8_D4_D2 no in-tree lit test reaches the rule at all, so an injected bug there is invisible to the tree corpus |

Full standard-pipeline scan of all 619 vmi_new tests: exactly one file reaches
R_TF_32_8_D4_C and none reaches R_TF_16_8_D4_D2. So the data form catches the
2x error before compilation, while the code form depends entirely on a
per-rule oracle test existing - and one of these two rules has none.

## 5. Recommendation

Use the hybrid the data supports: data plus interpreter for regular rules
(repetitive part maps, arithmetic ratios, cost/coverage checks wanted), and a
call/extraCode escape hatch only for genuinely irregular rules. Grounds: A
makes all three checks feasible, catches the injected 2x bug at check time, and
its generated artifact compiles faster than B's while remaining smaller to
check; B's only advantage here is five schema lines instead of thirty-one.

Honest counterexamples to the expected story:

1. Per rule the two forms cost the same to write (13 TD lines each). The data
   form's real cost is the shared schema (31 vs 5 lines) and its real gain is
   checkability, not brevity; the schema is paid once, so the advantage grows
   with rule count but is not visible on two rules.
2. A naive declared==emitted check against the existing VMIEmitRule.emit field
   would FAIL on the correct rules: emit is [CvtEven, CvtOdd] for the 2x rule
   (cost 2) and [P0..P3, Vor] for the 4x rule (cost 5), while the emitted plan
   is cost 6 and 7 - the declaration omits the per-result merge Vor and the
   loop multiplicity. The meaningful oracle is the emitted trace, and the
   existing emit field is an under-specification that this spike quantifies.
3. B's compile-time penalty is only ~0.1 s per rule at this size; on large
   rule sets the code form could still win on total bytes, so the compile
   argument is directional, not decisive.

## 6. Scope, limitations and remaining work

A and B are plan-level bypasses: they reproduce the emitter's step trace but do
NOT emit IR themselves, because wiring them as evalEmit alternatives would have
changed the default C++ path this task keeps frozen. IR equality is therefore
established by (a) default-path IR md5 invariance on all three cases and (b)
trace equality A == B == existing [VMI-RE]. To make A/B emit IR literally:

1. add --vmi-spike-program / --vmi-spike-code pass options to the VMIToVPTO
   pass (include/PTO/Transforms/Passes.td);
2. guard run() in VMIRuleEmitter.cpp for the two rule ids before evalEmit;
3. for A, generate a data include from VMISpikeRules.td behind an off-by-default
   CMake option; for B, generate one function per codeText block;
4. re-run the three probes and diff the IR against the unchanged default build.

Other limits: R_TF_16_8_D4_D2 has no in-tree test; its oracle here is the A-16
synthetic probe. The 2x error injection was run in-process by the test, not by
a mutated TD that the build consumed. Compliance: check_changed_code.py reports
4 files, 0 errors, 0 warnings.
