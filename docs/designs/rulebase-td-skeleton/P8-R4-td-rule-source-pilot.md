<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# P8-R4 pilot: TableGen as the executable rule source (one cast rule end to end)

> **Bypass.** The product emit path is untouched: `s1_rulebase.S1_RULES` still
> generates `VMIRuleTable.gen.inc`, and no code below is compiled or imported by
> ptoas. This change only adds a JSON reader/checker, extends the **unbuilt**
> `docs/designs/rulebase-td-skeleton` schema, and adds two CLI subcommands.
> Branch `feature/vmi-layout-solver-cost-rework`.

## 1. Toolchain and command

* Pinned tool: `/usr/bin/llvm-tblgen-18` (Ubuntu LLVM **18.1.3**). The same
  projection also passes with the local LLVM **19.1.7** and **21.1.8** builds.
* Command (exactly what `vmi_rulegen.sources.dump_records` runs; `$TB` is the
  pinned binary):

  ```text
  $TB -I docs/designs/rulebase-td-skeleton \
       docs/designs/rulebase-td-skeleton/VMICastConvertRules.td \
       -o /tmp/records.json --dump-json
  ```

* Determinism: 5 runs per version produce **1 distinct md5** each (18/19/21 are
  stable within a version). The three versions emit different JSON text (field
  ordering/`!locs`), but the projected covered row is identical, because the
  adapter resolves records by `def` name instead of array position.

## 2. JSON encoding (verified against the expanded records)

* `list<int>` -> JSON array; `bit` -> `0`/`1`; `string` -> JSON string.
* `dag` -> `{"kind":"dag","operator":<def>,"args":[...],"printable":"..."}`.
* Class inheritance -> `!superclasses` (e.g. `["VMIEmitRule"]`; an anonymous
  `LS<2>` is `["VMILayoutPattern","LS"]`).
* Anonymous class instances (`LS<2>`, `D<2>`, `GS<...>`) are top-level
  `anonymous_N` records; the field's reference carries the `def` name, so the
  adapter maps the record back through the `kind`/`factor`/`laneStride` fields.
  The `anonymous_N` numbering itself is not a cross-version contract and must
  not be keyed on.
* `PC_Any` is the shape default; the executable packed key is therefore **not**
  present in the schema for most rows (see section 5).

## 3. Adapter

New module `tools/vmi-rulegen/vmi_rulegen/td_table.py` (`COVERED_RULE_IDS`)
projects the records to the exact `VMIRuleDecl` initializer spelling and exposes:

* `--gen-td-rule-table [OUT]` — print the covered rows (or write `OUT`).
* `--check-td-rule-table [--cpp-rule-table F]` — byte-compare every projected
  row with the checked-in table row; non-zero on any mismatch or missing row.

The schema extension (unbuilt skeleton only) adds a rule-level packed override:

```tablegen
VMIPackedClass rulePackedClass = PC_Any;   // PC_Any = inherit shape.packedClass
```

and `let rulePackedClass = PC_Float;` on `R_XF_16_32_LS2_C` (its shape,
`ShCastChunk1`, is shared and carries `PC_Any`).

## 4. Byte-identical evidence

```text
$ python3 tools/vmi-rulegen/vmi-rulegen --gen-td-rule-table
    {"R_XF_16_32_LS2_C", VMIRuleOpClass::ExtF, 16, 32, "ls2", "c", "Float", false, false, false, ""},

$ grep 'R_XF_16_32_LS2_C' lib/PTO/Transforms/VMIToVPTO/VMIRuleTable.gen.inc
    {"R_XF_16_32_LS2_C", VMIRuleOpClass::ExtF, 16, 32, "ls2", "c", "Float", false, false, false, ""},

$ python3 tools/vmi-rulegen/vmi-rulegen --check-td-rule-table
[OK] check-td-rule-table
    R_XF_16_32_LS2_C: byte-identical
    metrics: {"coveredRules": 1, "matched": 1, "table": "VMIRuleTable.gen.inc"}
```

The check is not self-certifying: it reads the checked-in table, not the Python
source. A one-byte mutation of a scratch copy
(`--cpp-rule-table /tmp/mutated.inc`, `Float` -> `Floax`) fails with
`matched=0`, and an empty table fails with `missing`.

## 4.1 No behavior change (bypass evidence)

No file under `lib/`, `include/`, `tools/ptoas/` or any CMake target was
touched, so the built artifacts and every runtime gate are the pre-change
baseline. Measured on this tree:

```text
--check-cpp-rule-table                     OK (both tables in sync)
--check-drift                              OK legalRows=45 handLegalRows=45 families=28 rows=313
--check-candidates --check-dispatch        OK candidates=62 ties=0 probes=278; dispatch=13 probes=269
--shadow-run                               OK 288/288 bound, 288/288 emittable, 95/95 cases, L1=L2=L3=1.0
--shadow-rule-emit                         OK 36/36 modules, 103/103 functions, L1=97/103 L2=97/103
--shadow-byte-diff --runs 10               OK 380/380 identical, deterministic=True
llvm-lit -s -j 32 test/lit/vmi_new         617 discovered / 565 passed / 52 failed
llvm-lit -s -j 16 test/lit/vpto            630 discovered / 629 passed /  1 failed
check_changed_code.py --base HEAD          checked_files=5 errors=0 warnings=0
```

The two lit counts and the `--shadow-*` lines match the P8 round report, and the
build tree under test predates this change, so the failure set is unchanged by
construction.

## 5. Field coverage (32 rule ids present in both sources)

| C++ field | TableGen source | Round-trips? |
|---|---|---|
| `id` | record name | 32/32 |
| `opClass` | `op` + shared `CPP_OP_CLASS` | 32/32 |
| `sourceBits`/`resultBits` | `srcBits`/`dstBits` (single pair; 0 for relations) | 32/32 |
| `sourceLayout`/`resultLayout` | layout record -> token; `SameAsSrc` -> `same` | 32/32 |
| `widthRelation` | `guards` `G_SameWidth`/`G_WidthChanging` | 32/32 |
| `bf16PairGuard` | reconstructed: packed BF16F32 **and** src==dst layout | 32/32 here; 1 global exception |
| `packed` | `rulePackedClass` override, else `shape.packedClass` | 5/32 today; 27 need the rule to state it |
| `fastmathVariant` | none | 31/32; `R_TF_BF16_F32_CC` needs a variant axis |
| `groupSlotBf16Variant` | none | not exercised here; `R_TF_BF16_F32_GS` needs it |

* `packed` is genuinely per-rule element information: extf 16->32 is `Float`
  (f16->f32) for `R_XF_16_32_LS2_C` and `BF16F32` (bf16->f32) for
  `R_XF_BF16_F32_CC`; `srcBits`/`dstBits` cannot distinguish them. The skeleton's
  `PC_Any` shape default is lossy, and the 16->8 dense case is worse: the shape
  says `DenseFP8ToF32` while the row wants `FloatToDenseFP8`.
* `bf16PairGuard` is not "packed == BF16F32": `R_TF_32_16_D4_C` and
  `R_TF_BF16_F32_GS` are BF16F32 without the guard; the same-layout predicate
  fixes all but `R_TF_BF16_F32_GS` (`gs*`->`gs*`), so full fidelity wants a
  declared flag/guard rather than the reconstruction.

## 6. Not covered yet

* **Memory rules**: 69 `MEMORY_RULES` rows (key `(opClass, resultLayout)` +
  `procedure` + `variant`) have no TableGen record class at all.
* **Legality rows**: the 45 cast rows and 313 P2-P5 family rows come from
  `LEGALITY_ROW_DATA` plus the frozen manifests, not from TD records. (The cast
  legality *body* is already generated from the TD rules by Gen A; the row
  identity is not.)
* **Rule-set size**: TD holds 65 `VMIEmitRule` defs vs 118 `S1_RULES`; the id
  sets overlap on 32, leaving 86 executable rules to write/reconcile (and 33
  stale TD-only names to retire).
* **Variant axes** (`fastmath`, `groupSlotBf16`) and the `bf16Pair` guard.

## 7. Full-migration estimate

1. *Schema*: add the variant axis and the BF16-pair guard (small, but it is a
    design-doc §2.8 change and must keep Gen A's `shape.packedClass` untouched).
2. *Records*: write/reconcile the 86 missing cast rows and set `rulePackedClass`;
    add a memory record class and a memory switch (69 rows).
3. *Legality*: migrate the 313+45 row identities into TD and re-freeze the
    manifests, or keep them as the frozen oracle (they are independent today).
4. *Switch*: point `--emit-cpp-rule-table` at the TD projection, then replace
    `--check-cpp-rule-table`'s source with `--check-td-rule-table` and freeze.
5. *Verification*: the existing Gen A machinery (drift vs frozen manifest +
    shadow three gates + lit failure-name baseline) already covers the switch;
    no new acceptance harness is needed.

Order of magnitude: the cast records and switch are a few focused days; memory +
legality + design-doc variant work is 1-2 weeks. The main risks are (a) Gen A
and the emitter sharing `shape.packedClass` with opposite roles, (b) the frozen
manifest line anchors for legality rows, and (c) the two unmodelled variant axes.

## 8. Reproduction

```text
python3 tools/vmi-rulegen/vmi-rulegen --gen-td-rule-table
python3 tools/vmi-rulegen/vmi-rulegen --check-td-rule-table
python3 tools/vmi-rulegen/vmi-rulegen --check-td-rule-table --tblgen <tb>
python3 -m unittest discover -s tools/vmi-rulegen/tests -v
python3 tools/vmi-rulegen/vmi-rulegen --check-cpp-rule-table
python3 tools/vmi-rulegen/vmi-rulegen --check-drift
python3 tools/vmi-rulegen/vmi-rulegen --check-candidates --check-dispatch
python3 tools/vmi-rulegen/vmi-rulegen --shadow-run
python3 tools/vmi-rulegen/vmi-rulegen --shadow-rule-emit   --pto-test-opt <bin>
python3 tools/vmi-rulegen/vmi-rulegen --shadow-byte-diff --runs 10 --pto-test-opt <bin>
```
