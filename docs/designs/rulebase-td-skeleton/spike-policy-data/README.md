<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Spike: policy-data derivation (two families)

> **NOT part of the build.**  Nothing here is compiled, generated, installed or
> tested by CI, and no product path is modified.  Deleting this directory
> restores the tree exactly.  It is an independent experiment, sibling to
> [spike-extensible](../spike-extensible/), whose question is different: that
> spike data-ified the *expression grammar*; this one data-ifies the
> **parameter strategy** ("which pattern / which view / which type") and
> measures what must stay in C++.

## Question

For two families — (1) mask prefix (`N -> PAT_VL<N>` plus the truncf token) and
(2) the packed `bf16x2` view — can "what parameters this rule passes" be written
as declarative data, and can a **single ODS-derived constructor** emit the same
SSA the legacy C++ emitter does?

## Layout

| Path | Content |
|---|---|
| `code/ods_metadata.py` | Project `llvm-tblgen --dump-json` onto the op metadata the constructor reads |
| `code/policy.py` | The closed evaluator for the derivation kinds (prefix table, gated prefix, lookup/default, packed view) |
| `code/emit.py` | The ODS-driven constructor and the shared plan skeletons |
| `code/legacy_policy.py` | Hand transcription of the legacy C++ policies (the oracle) |
| `code/oracle.py` | Parse captured `pto-test-opt` IR into a typed subgraph |
| `code/isomorphism.py` | Order-insensitive SSA isomorphism on (op, operands, types, slot) |
| `code/run_experiment.py` | Driver for X1-X5; writes `data/results.json` |
| `data/policy.json` | The declarative policy |
| `data/rules.json`, `data/rules-probe.json` | Real rules and the extension probes |
| `data/types.json`, `data/types-probe-f16x2.json` | Type table and the one-entry new-type probe |
| `data/ods-ops.json` | Generated ODS metadata (committed so the spike runs without LLVM) |
| `data/oracle/*.ir` | Captured real emission for the five rules |
| `report.md` | Results, answers to Q1-Q4, and limits |

## Run

~~~bash
python3 code/run_experiment.py --repo <authority-tree>
~~~

Exits non-zero if any claim fails.  The recorded run is in `report.md`;
`data/results.json` is the machine-readable summary.

`data/ods-ops.json` is regenerated with the stock LLVM 19 TableGen:

~~~bash
python3 code/ods_metadata.py --repo <authority-tree> \
  --llvm-dir <llvm-19-tree> --out data/ods-ops.json
~~~

The captured oracle IR is regenerated with the built `pto-test-opt`:

~~~bash
pto-test-opt test/lit/vmi_new/<test>.pto \
  -vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment \
  -vmi-layout-assignment -vmi-to-vpto > data/oracle/<name>.ir
~~~
