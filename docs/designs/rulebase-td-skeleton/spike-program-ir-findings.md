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

# Data-plus-interpreter reaches real IR: single-rule end-to-end findings

> Authority tree: `.work/upstream-port/workspaces/port-upgrade-recon`,
> branch `feature/vmi-layout-solver-cost-rework`, base `9bd65e903`.
> Continues [spike-program-vs-code-findings.md](spike-program-vs-code-findings.md),
> which compared the two representations at plan level but emitted no IR.  This
> round makes expression A (data + interpreter) build the real IR for the two
> rules R_TF_16_8_D4_D2 and R_TF_32_8_D4_C, behind an off-by-default gate.

## 1. Switch and implementation choice

| item | value |
|---|---|
| build gate | `PTOAS_VMI_SPIKE_PROGRAM` (CMake `option`, default **OFF**) |
| runtime switch | pass option `vmi-to-vpto=vmi-spike-program=true` (default false) |
| selected path | controlled `evalEmit` branch: the two rules are interpreted from data, everything else keeps the existing plan |

Why a controlled run branch instead of a generated include: the bypass must not
change the default build, so the pass option itself is declared behind the same
TableGen preprocessor define (`#ifdef PTOAS_VMI_SPIKE_PROGRAM` in
`Passes.td`).  With the gate OFF the generated `Passes.h.inc` is byte-identical
to the pre-change one and no bypass token is compiled, so the default generated
tables, objects and binaries are unchanged.  A generated data include would have
required a new pto-tblgen backend and a new build target even when disabled, and
would not have kept the default artifacts byte-identical without the same gate
anyway.

The interpreter calls the *existing* construction helpers, so no emission
semantics are copied:

| primitive | helper it drives |
|---|---|
| `pset` | `VMIRuleProcedureLib::emitAllTrueMask` |
| `vcvt` | `VMIRuleEmitter::emitVcvt` |
| `vor` | `rewriter.create<VorOp>` |

The step records are the same `vmiRulePsetStep` / `vmiRuleVcvtStep` /
`vmiRuleVorStep` helpers, so the shadow `[VMI-RE]` trace is unchanged too.

## 2. What was built

| file | role | lines |
|---|---|---:|
| `lib/PTO/Transforms/VMIToVPTO/VMISpikeProgramBypass.cpp` | data table + interpreter (new, textual include, gated) | 237 |
| `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` | guarded member decl, include, `evalEmit` branch | +23 |
| `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals9.cpp` | publish the switch in `runOnOperation` | +5 |
| `include/PTO/Transforms/Passes.td` | gated `Option` | +10 |
| `CMakeLists.txt`, `include/.../CMakeLists.txt`, `lib/.../CMakeLists.txt` | gate plumbing | +22 |
| `tools/vmi-rulegen/tests/test_spike_program_mirror.py` | data/C++ mirror consistency test (new) | 190 |

The C++ table is a deliberate mirror of
`docs/designs/rulebase-td-skeleton/spike/VMISpikeRules.td`; the new mirror test
parses both and fails on any field drift (3 tests, all pass).

## 3. IR byte-equality (switch ON vs OFF)

Real lowered IR, same binary, pass options differ only by
`vmi-spike-program=true`.  `rem` is the in-tree
`test/lit/vmi_new/vmi_layout_rematerialize_relation.pto` LOWER pipeline,
`remsh` the same run in `vmi-rule-emit=shadow` mode.

| case | probe | rc off/on | stdout md5 (off == on) | stderr | steps |
|---|---|---|---:|---|---:|
| d1 | `/tmp/spike_probes/d1_truncf_16_8_d4_d2.mlir` | 0/0 | `feabb52bbbdc14e32c6f0bdd7c59c761` | identical | 9 |
| p32 | `/tmp/spike_probes/probe_32_8_d4_c.mlir` | 0/0 | `9f9dcbd34f219d2e505704a0538815a0` | identical | 9 |
| rem | `vmi_layout_rematerialize_relation.pto` | 0/0 | `6a74e2db37b5f3750f59e6f629a88f09` | identical | -- |
| remsh | same, shadow | 0/0 | `6a74e2db37b5f3750f59e6f629a88f09` | identical `[VMI-RE]` trace | 9/rule |

`d1` and `p32` are byte-identical to the previously recorded oracle IR
`/tmp/spike_oracle/d1.ir` and `/tmp/spike_oracle/p32.ir`.

Liveness negative control (temporary mutation, not committed): swapping the two
`vcvt` part indices of the 2x program changed the option-ON IR (`EVEN`/`ODD`
and source operands swapped) while the option-OFF IR stayed byte-identical to the
baseline.  Restored, the ON output returned to `feabb52b...`.  So the flagged
path really emits IR.

## 4. Default path unchanged (gate OFF)

| artifact | baseline | gate OFF, after change |
|---|---|---|
| 32 `*.gen.inc` | — | 32/32 md5-identical (ON-build and OFF-build snapshots equal) |
| `tools/pto-test-opt/pto-test-opt` | `95296ddbd63cb5b8ed4d6a27ca6e4eb6` | `95296ddbd63cb5b8ed4d6a27ca6e4eb6` |
| `python/ptoas/mlir/_mlir_libs/libPTOASCompiler.so` | `29da5f12c89423932cfd2282c57b4700` | `29da5f12c89423932cfd2282c57b4700` |
| `Passes.h.inc` (gate OFF tblgen) | pre-change header | `diff` empty |
| option in OFF tool | absent | absent (`grep` count 0) |

- Zero build: `ninja -n pto-test-opt <so>` reports no work.
- Incremental build: touching `VMIToVPTO.cpp` rebuilds it and relinks; md5
  stays `95296ddb...` / `29da5f12...`.
- lit/vmi_new: 619 discovered / 567 passed / **52 failed**; the 52 failure names
  are set-identical to the archived DP arm (`baseline/four_arm_verdict.result.json`;
  the 2 extra tests both pass).
- lit/vpto: 630 discovered / 629 passed / **1 failed**
  (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`), the recorded baseline name.
- Compliance: `check_changed_code.py --base HEAD` → `checked_files=8 errors=0 warnings=0`.

Two `G.FMT.11-CPP` findings were raised by the prefilter on braced `if` bodies
whose condition contains a call followed by an operator (`if (f() && ...)`,
`if (f() < 2) {`); the code already used braces, and the two conditions were
refactored to named booleans so the deterministic gate is clean rather than
suppressing it.

## 5. Measured numbers

Per-rule migration (C++ mirror plus shared schema):

| metric | R_TF_16_8_D4_D2 | R_TF_32_8_D4_C |
|---|---:|---:|
| part-map + prologue + body + record entry | 8 lines | 12 lines |
| new primitives | 0 | 0 |
| per-rule call escape hatches | 0 | 0 |
| emitter plan functions replaced | `evalNarrowWithParts` (shared) | `evalNarrowWithParts` (shared) |

Shared cost, paid once: 17 schema lines + 131 interpreter lines.  The
interpreter has 5 fallback guards (unknown rule, ratio mismatch, packed source,
non-unit result stride, arity mismatch); none is a per-rule escape.

Compile-time delta on the same translation unit (`VMIToVPTO.cpp`, GNU 13.3.0,
`-O2 -DNDEBUG`, direct compile, 5 runs each, interleaved):

| run | 1 | 2 | 3 | 4 | 5 | median |
|---|---:|---:|---:|---:|---:|---:|
| gate OFF | 60.043 | 59.526 | 59.620 | 58.494 | 59.374 | **59.526 s** |
| gate ON | 61.244 | 59.601 | 59.517 | 58.672 | 58.568 | **59.517 s** |

Delta median **-0.009 s** (ratio 1.000): the 237-line bypass is lost in the
noise of a 59.5 s TU.

## 6. Are the declared/emitted checks reusable on this path?

| check | reusable as-is? | evidence |
|---|---|---|
| declared == emitted over the *VMISpikeProgram data* | **yes** | the interpreter appends one step per primitive, so `plan.steps` is exactly `prologue + body x resultParts`; d1 9/9 and p32 9/9 against the recorded `[VMI-RE]` trace |
| cell coverage | **yes** | ratio derived from srcBits/dstBits; the data declares ratio 2 and 4, matching the bound parts |
| cost sum | **yes** | pset free, vcvt/vor one each: declared d1 6, p32 7 == emitted |
| declared == emitted over the existing `VMIEmitRule.emit` field | **no** | `R_TF_16_8_D4_D2.emit = [E_CvtEven, E_CvtOdd]` (cost 2) vs emitted 6; `R_TF_32_8_D4_C.emit = [P0..P3, Vor]` (cost 5) vs emitted 7.  The field omits the per-result merge `vor` and the loop multiplicity |

So the checks are directly reusable **on the data form**, but the existing
`emit` declaration is under-specified.  Migrating means either extending that
field with multiplicity + merge or retiring it in favour of the program record.

## 7. Conclusion and recommendation

Both rules emit byte-identical real IR with **zero new primitives and zero
per-rule escape hatches**; the shared interpreter is one function over the
existing helpers, the compile cost is unmeasurable, and the data-layer checks
hold.  Recommendation: **proceed with full migration**, phased as follows.

1. Land the shared schema + interpreter (this change already carries it, gated).
2. Convert rules whose plans are pset/vcvt/vor sequences first; the measured
   per-rule cost is ~8-12 data lines and no emitter function.
3. Extend the primitive vocabulary only with helpers that already exist
   (`vbitcast`, `vintlv`, `vdintlv`, `vzunpack`, `vsunpack`) as data
   primitives; each such extension is shared, not per rule, and its cost is
   counted once.
4. Reserve the explicit `call` escape for genuinely irregular plans (memory
   procedures, `EnsureLayout`, group-slot carriers) and count them; two rules
   give a zero-escape baseline but the whole 100+ rule table is not yet covered.
5. In the same migration, resolve the dead `emit` field: either add loop
   multiplicity + merge to it or delete it once the program record is the
   declaration.

Honest limits: the sample is two rules; the interpreter rejects packed bf16,
non-unit strides and any op needing a primitive outside pset/vcvt/vor, and those
fall back to the default plan.  Full-rulebase escape counts, and the fate of
`emit`, are the next measurement, not a claim of this round.

## 8. Commits

| commit | content |
|---|---|
| `9bf351e00` | gated data + interpreter bypass, mirror test, this report |
