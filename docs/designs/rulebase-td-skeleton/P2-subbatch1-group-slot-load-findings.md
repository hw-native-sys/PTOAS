<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P2 sub-batch 1: pto.vmi.group_slot_load migration findings

> Status: **landed and measured**.  `pto.vmi.group_slot_load` is the first memory
> op migrated to the rulebase: the memory rule table row `R_GSLOT_GS`, the C++
> drive entry and the Python rule data are landed, the hand-written
> `OneToNVMIGroupSlotLoadOpPattern` is deleted, and every lowered module is
> byte-identical to the pre-deletion build.  The scope plan is
> [P2-memory-inventory-and-charter.md](P2-memory-inventory-and-charter.md).

## 1. Authoritative tree and change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `d4b59bbe46`.
- Pre-deletion oracle: the `d4b59bbe46` build of `pto-test-opt`
  (md5 `e15f8f7f320a0ef1560dc6d349c3c347`), captured before the edits.
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` — the P2 `MemRule` record,
    `MEMORY_RULES = (R_GSLOT_GS,)`, `fact_group_slot_load_slots`,
    `match_memory_rule` and `cpp_memory_rule_table_text`.
  - `tools/vmi-rulegen/vmi_rulegen/cli.py` — `--emit-cpp-rule-table` /
    `--check-cpp-rule-table` now also emit/check the memory table; `--phase`
    gained `P4`/`P5` so the P4 entry is reachable by
    `--check-no-handwritten-emit`.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` — generated from
    `MEMORY_RULES`.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` — `VMIRuleOpClass::GroupSlotLoad`,
    `VMIRuleMemDecl`, `getMemoryRules`, `findMemoryRule`, the
    `lowerGroupSlotLoadParts` forward declaration and
    `OneToNVMIRuleGroupSlotLoadOpPattern`.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals2.cpp` — the
    `OneToNVMIGroupSlotLoadOpPattern` struct is deleted.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` — the
    registration is replaced and `traceRuleEmit` is threaded into the memory
    pattern set.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` — the
    `pto.vmi.group_slot_load` / `phase P4` entry.

## 2. Rule, key and plan

The memory key is `(op=group_slot_load, resultLayout)`; `R_GSLOT_GS` declares the
wildcard `gs*`, so it covers gs1/gs2/gs4/gs8/gs16/... exactly as the A-6 cast
wildcard does.  The guard is `getGroupSlotLoadLayoutFact`
(`VMILayoutSupport.cpp:2037-2057`) and the slot count stays a procedure input
read from the bound layout (`getGroupSlotLoadSlots`, `P1:1300-1331`).

```text
{"R_GSLOT_GS", VMIRuleOpClass::GroupSlotLoad, "gs*", "GroupSlotLoad"},
```

The C++ drive entry binds the result layout, looks the key up in
`getMemoryRules()` and calls the existing op-independent
`lowerGroupSlotLoadParts` (`P1:1332-1354`) — no per-op emission is copied, so
the §8.3 declaration/procedure boundary is respected.

**Step vocabulary extension**: one new emit-step kind, `op="call"` with
`part=<procedure>` (here `GroupSlotLoad`).  No other vocabulary was added.  The
shadow trace prints `[VMI-RE] step ... op=call part=GroupSlotLoad`.

## 3. Deleted hand-written branch

| deleted symbol | owner | replaced by |
|---|---|---|
| `OneToNVMIGroupSlotLoadOpPattern` (`P2:13-65@d4b59bbe46`) | `VMIToVPTOPatternInternals2.cpp` | `OneToNVMIRuleGroupSlotLoadOpPattern` → `R_GSLOT_GS` → `lowerGroupSlotLoadParts` |

The pattern's own validation is preserved: a non-group-slot / slots<=0 result
layout still fails the pattern, and an unsupported slot count still fails inside
`getGroupSlotLoadSlots`.  The registration moves from the structural/memory set
to the dedicated rule-memory pattern with `PatternBenefit(2)`.

## 4. Verification

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | all 5 `test/lit/vmi_new` cases containing `group_slot_load`, own RUN argv vs oracle | **5/5 byte-identical** |
| synthetic probe, direct op | `p_direct_valid.pto` (`slots8`, `slots1`) oracle vs new | **byte-identical**, exit 0 |
| synthetic probe, wildcard key | `p_valid.pto` (gs4/gs16 `slots8`, gs8 `slots1` ui8) | **byte-identical**, exit 0 |
| synthetic negative | `slots=3` and contiguous-layout probes | **rejected identically** (same stderr, exit 1) |
| per-rule marker | `-vmi-to-vpto=vmi-rule-emit=shadow` | `rule=R_GSLOT_GS status=hit` on all 7 functions of `vmi_to_vpto_group_slot_load.pto`, plus the direct probe |
| generated tables | `--check-cpp-rule-table` | **in sync** (cast + memory) |
| shadow S1 | `--shadow-run` | bound 288/288, emittable 288/288, cases 95/95, L1/L2/L3 1.0 |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | entries=38, **380/380** identical, deterministic |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62/0/278; 13/269 (unchanged) |
| handwritten emit | `--check-no-handwritten-emit --phase P4` | scopeOps=10, **H_op=0** |
| lit/vmi_new | `llvm-lit -s -j 64 test/lit/vmi_new` | **617 / 565 / 52**; 52-name fail set **name-identical** to the oracle build |
| lit/vpto | `llvm-lit -s -j 64 test/lit/vpto` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`, unchanged) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=6, **errors=0, warnings=0** |

The S1/rule-emit/byte-diff numbers are unchanged because the frozen shadow scope
is the cast set and no cast function contains `group_slot_load`; the memory op is
covered by the corpus A/B and the synthetic probes instead (the same evidence
model A-17 used for the strided BF16 keys).  A Python-side memory shadow scope
and a memory legality manifest remain open (section 6).

## 5. H_op / H_sym

| phase | scope ops | H_op | H_sym | residual |
|---|---:|---:|---|---|
| P1 | 9 | 0 | unknown (no registry dump) | none |
| P4 | 10 | 0 | unknown (no registry dump) | none |

The P4 entry's forbidden symbol is absent from its owner TU and its
`required_drive_entry` is the registered `OneToNVMIRuleGroupSlotLoadOpPattern`.
The `--registry-dump` variant of the gate is not re-run here: the existing P1
entries carry the literal template `lowerRule_<RuleId>`, which no real symbol
table contains, so that variant already fails closed on the placeholder
(pre-existing; out of P2 scope).

## 6. Open items

- **Memory legality manifest / C_fwd**: the memory class still has no pinned
  `hand-rows`-style manifest over the `VMILayoutSupport` memory queries, so
  `--check-coverage` remains cast-only.
- **Python memory shadow scope**: `interp.bind`/`shadow.py` are still cast-only;
  the memory rule is validated by whole-module A/B + synthetic probes rather than
  by `--shadow-run`.  A separate memory scope (not folded into
  `RULE_EMITTABLE_CAST_OP_NAMES`, so the L1/L2 step trace stays cast-shaped) is
  the next increment.
- **Sub-batch 2**: dense `load`/`store` (503/457-line emitters, load-safety and
  alignment axes) per the charter section 2.
