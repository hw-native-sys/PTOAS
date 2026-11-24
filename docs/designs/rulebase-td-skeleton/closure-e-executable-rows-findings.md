<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the License).
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Closure (e): executable rows for the lowerable TD-only cast records

> Authority tree: .work/upstream-port/workspaces/port-upgrade-recon
> Branch: feature/vmi-layout-solver-cost-rework; parent commit d104d36e8.
> Product-changing batch: VMIRuleTable.gen.inc moves for the named rows only;
> every other generated product is byte-identical and the pre-migration IR is
> reproduced.

## Landed

Closure (d) split the 9 TD-only cast records into a "lowerable" group (a) of 5
and a "never lowerable" group (b) of 4.  This batch promotes group (a)'s
executable cells into the generated table:

| record | generated row | plan reused (existing) | reachable cell |
|---|---|---|---|
| `R_FPI_SAMEWIDTH` | FPToSI 32->32 same/same FloatToInt | `evalFpToSiSameWidth` | fptosi f32->s32 (rank 0, so it is the winner; IR unchanged) |
| `R_FPI_WIDEN_DENSE` | FPToSI 16->32 same/same FloatToInt | `evalLaneStrideSingleVcvt` | none: the legal dense cell is ls(2)->c() and stays `R_FS_16_32_LS2_C` (priority 90 > 80) |
| `R_XF_16_16_C_C` | ExtF 16->16 c/c Float | `evalSameWidth` | none: `pto.vmi.extf` requires a wider result; the same-width fp<->fp path is truncf (`R_TF_16_16_CC`) |
| `R_XF_8_32_LS4_C_ANY` | ExtF 8->32 ls4/c DenseFP8ToF32 | `evalPackedWidenLaneStrideSingle` | none: same key as `R_XF_8_32_LS4_C` (priority 90 > 60) |

The two records that needed a concrete emitter-key class gained
`rulePackedClass = PC_FloatToInt`; the generator rejects a `PC_Any` class
(`record ... has no concrete packed class`).  The emitter routing is four
identifier additions to existing `evalEmit` dispatch sets, so no new
hand-written emit branch was introduced.  The `.td` framing comment now records
the measured split instead of the old "product-changing batch" note.

`R_SWC_IDENTITY` is **not** promoted.  Its op is the solver-query pseudo-op
`same-width-cast`, which has no `pto.vmi.` prefix and therefore no
`VMIRuleOpClass`; even after adding a packed class the generator fails with
`op 'same-width-cast' does not carry the 'pto.vmi.' prefix`.  It is a
coverage/solver record, not an emitter, and stays TD-only.

## Oracle evidence (pre-migration build vs now)

Pre-migration build: `builds/vmi-layout-solver-upstream/tools/pto-test-opt`
(tree 30c6709c9).  Pipeline:
`-vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment -vmi-layout-assignment -vmi-to-vpto`.

| probe | cell | pre rc / md5 | now rc / md5 | IR |
|---|---|---|---|---|
| `probe_fpi_samewidth` | fptosi f32->s32 c/c | 0 / 3fa4eba1f3e13cad3fd8e37f1f969675 | 0 / 3fa4eba1f3e13cad3fd8e37f1f969675 | identical |
| `probe_fpi_widen_dense` | fptosi f16->s32, ls(2)->c() | 0 / 3fa4eba1... | 0 / 3fa4eba1... | identical |
| `probe_xf_16_16` | same-width fp<->fp bf16->f16 | 0 / 3fa4eba1... | 0 / 3fa4eba1... | identical |
| `probe_xf_8_32_ls4` | extf f8->f32 ls(4)->c() | 0 / 3fa4eba1... | 0 / 3fa4eba1... | identical |
| `probe_legacy_fpi_samewidth` | legacy fptosi 32->32 | 0 / 31eedfb951e9f2b23085906942290d4f | 0 / 31eedfb951e9f2b23085906942290d4f | identical |
| `probe_legacy_fpi_widen_same` | legacy fptosi 16->32 c/c (layout assignment rewrites to ls2->c) | 0 / bd1408195b9db7a78610bd65deb52ef3 | 0 / bd1408195b9db7a78610bd65deb52ef3 | identical |
| `pto.vmi.extf` 16->16 | rejection | rc 1 | rc 1 | diagnostic identical |

The `[VMI-RE]` trace moves exactly one hit:
`probe_fpi_samewidth` / `probe_legacy_fpi_samewidth` now report
`rule=R_FPI_SAMEWIDTH status=hit steps=2` (was `R_FS_32_32_SAME`, same 2
steps); the other three cells still report their existing rows.

## Products

```text
VMIRuleTable.gen.inc   28ff362463995e8a540bb99007a64615 -> b72702129fc5dd829cef3e8917d84ae4
rows                   118 -> 122 (4 added, 0 removed, 0 reordered)
all other 31 .gen.inc  byte-identical (md5 list unchanged)
```

`diff -u` is exactly four `+` lines and no `-` line:
`R_FPI_SAMEWIDTH`, `R_FPI_WIDEN_DENSE`, `R_XF_8_32_LS4_C_ANY`,
`R_XF_16_16_C_C`.  The row positions follow the derived
`(rank asc, priority desc, specificity, name)` order.

## Gates

```text
--check-candidates      candidates=127 staticDuplicateKeys=0 probeTies=0 probes=1063
--check-dispatch        13 rules / 269 probes
--hand-rows             phaseMismatches=0 coverageReady=true rows=95
--check-coverage        forwardRows=87 reverseRules=127 phaseMismatches=0
--check-td-legality     313/313 + 45/45
--check-no-handwritten-emit --phase P2 --registry-dump   H_op=0 H_sym=0 / 9 ops
unittest                40/40
lit/vmi_new             619 discovered / 567 passed / 52 failed; failure set identical
lit/vpto                630 discovered / 629 passed / 1 failed; failure set identical
compliance              0 errors / 0 warnings (checked_files=4, --base HEAD)
```

The two new lit files are
`test/lit/vmi_new/vmi_closure_batch5b_executable_rows.pto` (four positive
cells) and `test/lit/vmi_new/vmi_closure_batch5b_rejected_rows.pto` (the two
equal-width / equal-layout rejection paths).  They raise the discovered count
617 -> 619 and both pass.

## Manifest

The change touches neither the pinned cast tables
(`30ade73a3:.../VMILayoutSupportCastTables.inc`) nor the layout-query code, so
the frozen `hand-rows.pinned.json` stays valid: `--hand-rows` and
`--check-coverage` are green with `phaseMismatches=0` and identical metrics.
A `--freeze-hand-rows` re-run on this tree stops at the pre-existing
`preferred:66 has no ops[]` oracle gap (unrelated to this batch, which changes
no query), so the manifest is left byte-identical rather than rewritten with a
different oracle.  `--check-td-legality` (the manifest/row identity gate) is
green.

## Residual

Group (b)'s four records stay TD-only (no element-pair contract).  No
executable row was added for a non-lowerable cell.
