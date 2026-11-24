<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Spike: extensible emission framework (E1/E2/E3)

This directory is an **independent experiment**.  Nothing here is wired into
CMake, the build, the test suite, or any product path; deleting the directory
restores the tree exactly.  It is the executable half of
[../../process/extensible-emission-architecture.md](../../process/extensible-emission-architecture.md).

## What it is

A minimal, self-contained implementation of the proposed architecture:

- `eel/` — the **fixed framework**.  `eel/interpreter.py` walks a rule body,
  resolves domains and index expressions, resolves operands, asks the
  primitive registry for a result type and a construction, and records the SSA
  graph.  It contains no rule id and no leaf name.
- `data/` — the **data language**: a type table, a primitive registry and a
  rule table in a small line-oriented notation (EDL).
- `eel/legacy.py` — the **oracle**: hand transcriptions of the current C++
  emit procedures, used as the differential reference.
- `eel/isomorphism.py` — order-insensitive SSA isomorphism on
  (op, operands, types, result slot).
- `experiments/run_experiments.py` — the E1/E2/E3 experiments and a negative
  control.

## Run

```bash
python3 experiments/run_experiments.py
```

The script writes `experiments/results.json` and exits non-zero if any claim
fails.  The captured output of the reference run is in
[report.md](report.md) and `experiments/last-run.txt`.

## What it proves, and what it does not

Proves (see report.md for the exact diffs and line counts):

- E1: a fourth same-shape rule is accepted by appending rule data; the
  framework digest is unchanged and the emitted SSA is isomorphic to the
  legacy procedure.
- E2: a new packed type is a one-line type-table addition; the framework is
  untouched and a rule that names the type emits.
- E3: a new ISA instruction is exactly one primitive registration; the
  framework is untouched and a rule that uses it emits.

Does not prove: MLIR type legality, verifier behavior, numeric/simulator
semantics, or that the production emitter can be replaced without a
byte-diff/CA-model migration gate.  The framework is a Python model of the
proposed mechanism, not a product implementation; see report.md section
"Limits".
