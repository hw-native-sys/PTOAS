<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# S2 status: L3 whole-module byte diff landed; Gen B drive + hand-written emit deletion BLOCKED

Status: **DRIVE/DELETE NOT EXECUTED — behavior preserved.** L3 was upgraded from
the SSA-normalised record compare to a strict whole-module byte diff and run over
the S1 scope. No product code was changed, so there is nothing to roll back; the
branch, the tooling and the metrics are preserved (A0 section e.3 escape clause).

* Authoritative tree: this worktree, branch feature/vmi-layout-solver-cost-rework,
  write baseline 8661ef2d2 (code baseline 30ade73a3).
* A0 criteria: docs/designs/vmi-lowering-rulebase-A0-emission-facts.md section e.
* Priors: P1-migration-findings.md (BLOCKED), shadow/REPORT.md (S1).

## 1. L3 upgraded to a whole-module byte diff

New tool command (not wired into CMake / the ptoas build / any lit test):

~~~text
tools/vmi-rulegen --shadow-byte-diff [--runs N] [--pto-test-opt <bin>]
~~~

It replays each in-scope case's own frozen RUN argv (same pass pipeline, same
input) N times, prints with -mlir-print-op-generic, and byte-compares the whole
module against the S0 golden. It writes shadow/byte-diff.json and
shadow/BYTEDIFF.md. The old S1 L1/L2/L3 record compare is unchanged and still
runs via --shadow-run.

Baseline (pto-test-opt
.work/upstream-port/builds/port-upgrade-recon/tools/pto-test-opt/pto-test-opt):

| Metric | Value |
|---|---|
| in-scope lower entries | 14 |
| runs per entry | 10 |
| whole-module byte-identical observations | 140 / 140 = 100% |
| entries identical on every run | 14 / 14 |
| deterministic across runs | yes (first-difference list empty) |

The S1 structural shadow is unchanged: 32/32 L1, 32/32 L2, 32/32 L3;
post-layout bound 112/192 = 58.33%.

## 2. Why drive + deletion is not byte-identical from the current interpreter

The A0 section e.3 deletion condition is a strict whole-module byte diff against
the baseline above, over N >= 10 runs, with variant coverage 100% and C_fwd 100%.
The S1 interpreter is a plan calculator, not an emitter, and the gap is
structural, not cosmetic:

| Drive-readiness metric | Value |
|---|---|
| in-scope pure-cast functions | 34 |
| single-function modules (whole-module renderable) | 3 |
| lower functions whose entry block has physical multi-arg parts | 24 / 34 |
| emitted ops / predicted steps | 222 / 269 |
| functions where emitted op count != predicted step count | 12 / 34 |
| rules exercised | 16 |

Concrete byte-level differences (function -> emitted vs predicted op stream):

* vmi_to_vpto_bf16_same_layout_intlv.pto ext_d2 / ext_d4 / ext_ls2 / ext_ls4:
  the emitter starts with arith.constant (the zero-fill scalar) before
  pto.pset_b16; the interpreter predicts pto.pset_b16 first and never emits the
  constant. First byte difference is line 1 of the function (missing
  arith.constant), offset 0 of the emitted region.
* vmi_to_vpto_bf16_same_layout_intlv.pto trunc_d4: same missing leading
  arith.constant (emitted 15 ops, predicted 14).
* vmi_layout_assignment_bf16_f32_preference.pto bf16_f32_dense_cast_preference:
  the lower function has no cast ops at all (emitted 0), while the bind-side
  interpreter predicts 27 steps; the bind and lower function sets are not in
  1:1 correspondence.
* The interpreter binds only the bind-side cast op; the lower corpus splits it
  into physical parts (24/34 functions), which the bind-side prediction does not
  enumerate.

These are the same two root causes recorded in P1-migration-findings.md: the
emit vocabulary/facts are incomplete (missing arith.constant / zero-seed role)
and the emitter's physical-part expansion is a process, not present in the rule
data. Reproducing the baseline byte-for-byte would require an in-process Gen B
interpreter and a shared procedure library (A0 section d), i.e. the greenfield
P1.0 effort, not a bounded S1 renaming. Per A0 section e.3, renaming a per-op
emitter, moving the inline sequence to another file, or writing the procedure
library as a new per-op if-chain is explicitly forbidden, so drive/deletion was
not forced.

## 3. Gates (all unchanged; no product code touched)

| Gate | Result |
|---|---|
| lit/vmi_new | 617 discovered / 565 passed / 52 failed |
| lit/vpto | 630 discovered / 629 passed / 1 failed (vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto) |
| --check-coverage --phase P1 | exit 0 (forwardRows=27, phaseMismatches=0, reverseRules=62) |
| --check-no-handwritten-emit --phase P1 | exit 1 (H_op=10; --registry-dump not supplied, criterion 2 not evaluated) |
| --shadow-run | exit 0, L1/L2/L3 = 32/32 |
| --shadow-byte-diff --runs 10 | exit 0, 140/140 |
| check_changed_code.py --base HEAD | checked_files=2 errors=0 warnings=0 |

--check-no-handwritten-emit --phase P1 still exits 1 because the S1 rulebase
covers only the dense extf/truncf boundary; coverage is not full, which A0
section e.2 anticipates.

## 4. Change scope of this batch

Tooling/docs only; no lib/, include/ or tools/ptoas/ change:

* tools/vmi-rulegen/vmi_rulegen/bytediff.py (new)
* tools/vmi-rulegen/vmi_rulegen/cli.py (new --shadow-byte-diff / --runs)
* tools/vmi-rulegen/README.md (usage/description)
* docs/designs/rulebase-td-skeleton/shadow/BYTEDIFF.md and byte-diff.json (new, generated)
* docs/designs/rulebase-td-skeleton/shadow/README.md (file table)
* this document

## 5. End-to-end (gbmc-amp-dep / truncf-amp2)

Runner: test/vpto/scripts/run_host_vpto_validation.sh, DEVICE=SIM,
ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.0.0, PTOAS_BIN = the unchanged
port-upgrade-recon build (this batch changed no product code and did not rebuild).

| case | Total tick (2 runs) | kernel lib*_kernel.so md5 | compare |
|---|---|---|---|
| gbmc-amp-dep | 3280 / 3283 | 5603aabaa5f8d5904066a4b8af79bfe5 | passed |
| truncf-amp2 | 3037 / 3045 | d4fc02e38f41996277e8a823b69d058a | passed |

truncf md5 matches the 2026-10-02 recon_e2e upgrade record exactly; gbmc md5
differs from that record (d3faebec...). That record predates this batch and
reflects the intervening rebuild of the port-upgrade-recon compiler, not this
tooling-only change. Total tick is single-run simulator output and varies by
several ticks between runs.
