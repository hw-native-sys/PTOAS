<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Uncovered FP8/HiF8 cast cells

This is a read-only compiler audit on 2026-10-13 in the authority worktree,
using `build-recon/tools/pto-test-opt/pto-test-opt`. It does not establish
simulator/NPU execution or numerical equivalence. N is 1/2/4/8/64/128/256.
The binary SHA-256 was
`745a57d4772cc6b0e511a41e8e65ab2da79c01be83cb57ebbe264fbd99f73ae5`
before and after the final sweep; its modification time was unchanged at
2026-10-13 14:06:36 +0800. The final 882-record JSONL was byte-identical
to a prior sweep (`cmp` exit 0).
`c` is contiguous, `dK` is deinterleaved K, and `lsK` is contiguous with
lane stride K. Narrowing uses omitted rounding and `saturate="SAT"`;
widening uses no attributes. The narrowing types are f32/f16/bf16 to
f8E4M3FN/f8E5M2/HiF8. Widening covers the seven 8-bit types in the probe
to f16/bf16/f32. The trial's already covered narrowing `c->ls4/ls2` rows
are excluded.

## Reproduce

Run from this worktree (substitute the absolute paths on another machine):

```sh
python3 docs/designs/rulebase-td-skeleton/process/probe-vcvt-fp8-uncovered.py \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt \
  .work/fp8-uncovered-audit-stable.jsonl --workers 8
```

The script runs five independent gates on every cell: parse/unified verifier;
`-pto-validate-vmi-layout-ir`; full registered legacy pipeline
(`-vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment
-vmi-layout-assignment -vmi-to-vpto -verify-each`); raw direct
`-vmi-to-vpto -verify-each`; and opt-in trial
`-vmi-to-vpto=vmi-parts-trial=true -verify-each`. Each JSONL record carries
per-gate success/error and ordered physical operations on full VPTO success.
Observed output:

```text
cells=882
narrow 147 {'verifier': 147, 'layout': 147, 'legacy': 76, 'direct': 0, 'trial': 0}
widen 735 {'verifier': 735, 'layout': 735, 'legacy': 217, 'direct': 0, 'trial': 84}
```

The assigned-layout validator accepted all 882 syntactically assigned
inputs. That gate alone does not prove a legal cast relation or a complete
physical lowering: the full legacy pipeline rejects 589 of them.

## Narrowing

These N sets succeed through the **complete legacy VPTO pipeline** for
each listed destination. Every source/result pair in the table also passes
the unified verifier and assigned-layout validator at all seven N values.
The current raw direct and opt-in trial passes fail every one of these
uncovered relations with residual conversion operations.

| Source and relation | Destinations | Legacy VPTO N | Distinct physical data flow |
| --- | --- | --- | --- |
| f32 `d2->ls2` | both FP8, HiF8 | 2/4/8/64/128/256 | `P0,P2` conversions plus `vor`; N256 has two merged groups |
| f32 `d4->c` | both FP8, HiF8 | 4/8/64/128/256 | `P0..P3` conversions and three `vor` |
| f32 `c->c` | both FP8, HiF8 | 256 | four `vdintlv`, four conversions, three `vor` |
| f16 `d2->c` | both FP8, HiF8 | 2/4/8/64/128/256 | `EVEN,ODD` conversions plus `vor` |
| f16 `c->c` | both FP8, HiF8 | 128/256 | `vdintlv`, `EVEN,ODD` conversions, `vor`; source wiring differs at N128/256 |
| bf16 `d2->c` | both FP8 | 2/4/8/64/128/256 | `EVEN,ODD` conversions plus `vor` |
| bf16 `c->c` | both FP8 | 128/256 | `vdintlv`, `EVEN,ODD` conversions, `vor` |

The FP8/HiF8 trial's five `c->ls4/ls2` graphs use only `P0` or `EVEN`
conversions and no merge/interleave. Therefore none of the successful
relations above is the same physical graph. `bf16->HiF8` passes the unified
verifier but has no physical `pto.vcvt` type pair and no full VPTO success.
Failures at small N include `d2->ls2` N1, `d4->c` N1/2, and `d2->c` N1;
most `c->c` sizes fail with no registered `pto.vmi.truncf` relation. Exact
legal rounding and both saturation variants for these relations were also
audited in `vcvt-fp8-narrow-exact-matrix.md`; this probe fixes attributes
to one representative default cell per type/layout/N.

## Widening

For every one of the seven source formats, only f32 results complete the
legacy VPTO pipeline. f16/bf16 destinations pass the unified verifier and
assigned-layout validator, but no tested N/layout reaches complete VPTO.
The table applies to all seven source formats:

| Source/result relation | Legacy VPTO N | Trial VPTO N | Physical data flow |
| --- | --- | --- | --- |
| 8-bit `c->d4` f32 | 4/8/64/128/256 | same | four conversions |
| 8-bit `ls4->c` f32 | 1/2/4/8/64/128/256 | same | one/two/four conversions by N |
| 8-bit `c->c` f32 | 1/2/4/8/64/128/256 | none | bitcasts around one/two/four conversions |
| 8-bit `ls2->c` f32 | 1/2/4/8/64/128/256 | none | bitcasts and `vpack`; N256 also uses `vor` |
| 8-bit `c->d2` f32 | 2/4/8/64/128 | none | bitcasts around two conversions |

Thus 133 widening cells complete the old pipeline outside the existing
84 trial cells. They have different physical data flow from the registered
`c->d4` or `ls4->c` graphs. `c->d4` N1/2 and `c->d2` N1/256 do not lower.
Raw direct widening fails all 735 tested cells; the opt-in trial succeeds
only on its 84 registered f32 cells. A verifier pass alone is not evidence
for adding f16/bf16 widening rows or claiming executable support.
