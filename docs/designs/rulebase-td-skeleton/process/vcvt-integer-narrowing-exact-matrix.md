<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Unified integer vcvt narrowing: exact dense matrix

## Scope and reproduction

Measured in the authoritative
`.work/upstream-port/workspaces/port-upgrade-recon` worktree against the
frozen `.work/build-recon/tools/pto-test-opt/pto-test-opt` binary, SHA256
`745a57d4772cc6b0e511a41e8e65ab2da79c01be83cb57ebbe264fbd99f73ae5`.
This tests pre-assigned layouts, IR verifier and lowering, not numerical
execution or automatic layout assignment. The complete per-cell JSONL is a
local run artifact, not a checked-in source file.

The script generates all 27 ordered integer narrowing type pairs:
`{si,ui,signless i}32 -> {si,ui,signless i}16/8` and
`{si,ui,signless i}16 -> {si,ui,signless i}8`. Each pair is tested with
`SAT` and `NOSAT`, `N={1,2,4,8,64,128,256}`, and four layouts:
`c->ls2`, `c->ls4`, `d2->c`, `d4->c`. It runs the unified verifier,
legacy plus layout validation, direct VPTO, and legacy VPTO independently;
the successful graphs retain ordered vector ops, physical part labels,
input/result chunk types, and exact `vcvt` lines.

From the authority worktree:

```bash
python3 docs/designs/rulebase-td-skeleton/process/probe-vcvt-integer-narrowing.py \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt \
  --jsonl /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/artifacts/vcvt-integer-narrowing.jsonl
```

Selected stdout from the completed run (exit 0):

```text
binary_sha256=745a57d4772cc6b0e511a41e8e65ab2da79c01be83cb57ebbe264fbd99f73ae5
cells=1512 type_pairs=27 attribute_pairs=54
statuses=0000:28 1100:1011 1111:473
stage_passes=verify:1484 layout:1484 direct:473 legacy:473
intersection_graphs=vbitcast1:144 vbitcast2:27 vbitcast4:18 vcvt1:78 vcvt2:15 vcvt2+vor1:126 vcvt4:12 vcvt4+vor2:18 vcvt4+vor3:30 vcvt4+vor3+vbitcast5:5
intersection_equal_graphs=473/473
```

Status digits are ordered verifier/layout/direct/legacy. Every verified
cell passes the separate legacy layout validator, including 1,011 cells
that both VPTO paths fail (`1100`). The only verifier rejection is all 28
`si32->si8 SAT` cells (`0000`); the unified contract explicitly permits
only NOSAT for this pair (`VMICvt.cpp:499-511`). There are no direct-only
or legacy-only successes in this measured domain.

## Exact intersection for the next TD batch

`S32={si32,ui32,i32}`, `S16={si16,ui16,i16}`, and
`D16={si16,ui16,i16}`. `iN` means signless, not signed. Every tuple below
passed all four stages. The count column is the number of exact
`(source,result,SAT/NOSAT,N,layout)` cells; it sums to 473.

| Source -> result | Attribute | Layout and N | Cells |
| --- | --- | --- | ---: |
| Every `S32 -> D16` pair | SAT, NOSAT | `c->ls2`: all seven N; `d2->c`: N=2/4/8/64/128/256 | 234 |
| Every `S16 -> ui8` pair | SAT, NOSAT | `c->ls2`: all seven N; `d2->c`: N=2/4/8/64/128/256 | 78 |
| Every `S16 -> {si8,i8}` pair | NOSAT only | `c->ls2`: all seven N | 42 |
| Every `S32 -> ui8` pair | SAT, NOSAT | `c->ls4`: all seven N; `d4->c`: N=4/8/64/128/256 | 72 |
| Every `S32 -> {si8,i8}` pair | NOSAT only | `c->ls4`: all seven N | 42 |
| `si32 -> si8` | NOSAT only | `d4->c`: N=4/8/64/128/256 | 5 |

These are IR-level candidate signatures. A TD/PDLL entry still needs its
own graph instance and shadow-table check; the matrix does not establish
runtime numeric equivalence or automatic allocator selection.

## Physical graph families

The 473 direct outputs and their matching legacy outputs have identical
captured graphs, including ordered vector ops, `part` values, physical
chunk types, and `vcvt` lines. They fall into these graph shapes:

| Tuple family | Physical graph |
| --- | --- |
| All successful `c->ls2/ls4` with NOSAT | One `pto.vbitcast` per physical source/result chunk; 1, 2, or 4 chunks depending on N and width; no physical `vcvt` |
| Successful `c->ls2/ls4` with SAT | One physical `vcvt` per chunk (1, 2, or 4), each using `part=EVEN` for 2x or `P0` for 4x, with `sat=SAT` |
| Successful `d2->c` (SAT or NOSAT) | `EVEN` and `ODD` `vcvt` leaves plus `vor`; 2 leaves/1 merge, or 4 leaves/2 merges for 32-bit source at N=256 |
| `S32->ui8 d4->c` (SAT or NOSAT) | Four `vcvt` leaves with `P0/P1/P2/P3`, three `vor` merges |
| `si32->si8 NOSAT d4->c` | Four input bitcasts to `ui32`, four `ui32->ui8` `vcvt` leaves with `P0/P1/P2/P3`, three `vor`, then one result bitcast to `si8` |

The physical `vcvt` leaves use `b32` masks for 32-bit sources and `b16`
for 16-bit sources; their SAT/NOSAT attribute is preserved on the
`d2/d4->c` graphs. The special `si32->si8` graph also emits `b8` mask
setup. A bitcast-only NOSAT graph, a SAT `vcvt` graph, and the alias graph
are distinct TD skeletons despite sharing a logical width/layout relation.

## Excluded boundaries

- `si32->si8 SAT` fails the unified verifier for every N/layout. The
  `ui32->ui8 SAT` alias would clamp to a different range, so it is not a
  replacement.
- `16->8` or `32->8` with destination `si8/i8` and SAT passes the
  unified verifier except for that one pair, but no tested layout lowers
  completely. Representative `si16->si8 SAT d2->c` fails physical
  `pto.vcvt` type-pair verification.
- `d2->c` at N=1 and `d4->c` at N=1/2 have insufficient physical parts
  for the dense merge graph. Among NOSAT 32-to-8 conversions with a
  `si8/i8` result, only `si32->si8` has a successful `d4->c` alias;
  the other tested type pairs fail the physical type-pair contract. The
  `c->ls4/d4->c` relations on 2x narrowing and
  `c->ls2/d2->c` on 4x narrowing produce no complete lowering here.
- A layout-validation pass is not a physical-graph oracle: it accepts all
  1,484 verifier-legal cells, while only 473 lower completely. Examples
  include `si32->si16 SAT c->ls4` (cast relation mismatch in legacy) and
  `si16->si8 SAT d2->c` (physical type pair unsupported).

The per-cell JSONL makes every rejection and graph inspectable without
repeating the scan. For example:

```bash
jq -r 'select(.source == "si32" and .result == "si8" and .saturation == "NOSAT") | [.count, .layout, .stages.direct.ok, (.stages.direct.graph.ops // [] | join(","))] | @tsv' \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/artifacts/vcvt-integer-narrowing.jsonl
```
