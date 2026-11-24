<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Remaining integer widening `vcvt` TD candidates

## Current legality boundary

This note records a historical 21-pair lowering audit. The current unified
`vcvt` verifier rejects the nine pairs with signless `i8/i16` sources because
their extension semantics are unspecified. The measured successes for those
pairs remain useful evidence of the old path divergence, but are not legal TD
candidates. Of the 31 equal seven-count cells below, 17 have explicitly
unsigned sources and remain eligible; the 14 `i16`-source cells are excluded.
The currently legal uncovered integer widening set is 12 pairs.

This read-only audit covers the 21 retained integer widening pairs outside
[trial TD lines 196-258](../../../../lib/PTO/Transforms/VMIToVPTO/VMICvtTrialPatterns.td).
There are 27 ordered pairs from `{si8,ui8,i8}` to each 16/32-bit spelling,
and from `{si16,ui16,i16}` to each 32-bit spelling. Six same-signedness
pairs already have [108 trial cells](vcvt-integer-widening-pdll-trial.md).
Here `iN` means signless, not signed. The initial inventory below reads
saved compiler artifacts; later sections record current-binary comparisons.
Neither source establishes numeric equivalence for differing graphs.

## Exact saved successes

The [N64 inventory](vcvt-type-attribute-inventory.md) tested all 21 pairs
with omitted `rounding`, `saturate`, and `pmode`, across nine pre-assigned
dense layout pairs. Its saved
`.work/artifacts/vcvt-type-inventory/vcvt-type-layouts.jsonl` (relative
to the PTOAS-5 checkout root) has 189
rows for these pairs. In the table, `c` is contiguous, `dK` is
deinterleaved K, and `lsK` is lane stride K. `B` means both raw direct
`-vmi-to-vpto` and legacy-to-VPTO completed, `D` direct only, and `L`
legacy only. Blank relations failed both in this sample. The JSONL saves
success, first error, and physical `vcvt` count, but **not** complete VPTO
text or SSA; `B` does not yet mean byte-identical graphs.

| Pair | `c->d2` | `ls2->c` | `c->d4` | `ls4->c` |
| --- | :---: | :---: | :---: | :---: |
| `si8->ui16` | D | D | | |
| `si8->i16` | D | D | | |
| `ui8->si16` | D | | | |
| `ui8->i16` | B | | | |
| `i8->si16` | D | D | | |
| `i8->ui16` | B | D | | |
| `i8->i16` | B | B | | |
| `si8->ui32` | | | | D |
| `si8->i32` | | | D | D |
| `ui8->si32` | | | D | |
| `ui8->i32` | | | B | |
| `i8->si32` | | | D | D |
| `i8->ui32` | | | L | D |
| `i8->i32` | | | B | B |
| `si16->ui32` | D | D | | |
| `si16->i32` | D | D | | |
| `ui16->si32` | D | | | |
| `ui16->i32` | B | | | |
| `i16->si32` | D | D | | |
| `i16->ui32` | B | B | | |
| `i16->i32` | B | B | | |

The totals are **12 B, 22 D, one L** among 189 sampled cells. All 21
pairs have at least one success, but the other 154 N64 cells failed both
paths. The only L cell is `i8->ui32 c->d4`: raw direct reports an
unsupported physical type pair, whereas `i8->ui32 ls4->c` is D and its
legacy path reports that same physical rejection. This layout-dependent
route difference needs a full graph comparison before any TD alias is chosen.

The separate [seven-count dense audit](vcvt-integer-widening-exact-matrix.md)
examined `si16->ui32` at N=`1/2/4/8/64/128/256`. Exactly 18 direct-only
cells complete: `ls2->c` at all seven N, `c->d2` at N=2/4/8/64/128/256,
and `d2->d4` at N=4/8/64/128/256. Its legacy path rejects all 63 sampled
cells at the `extsi` result-signedness check. The 18 direct graphs are
captured: `ls2->c` converts straight to `ui32`; `c->d2` and `d2->d4`
convert to `si32` and then bitcast each result chunk to `ui32`.
The [18-cell trial](../../../../test/lit/vmi_new/vmi_to_vpto_vcvt_si16_ui32_direct_matrix_trial.pto)
now checks complete direct/trial VPTO equality and each legacy failure on
those exact pre-assigned layouts. It remains an opt-in direct-only witness.
The two N64 successes in the table are part of those 18, not additions.
The five B pairs scanned below are additional seven-count comparisons;
the other 15 pairs have no such exact scan in this note.

## Pre-tightening comparison of the 12 B cells

Before the signless-source verifier tightening, the shared `pto-test-opt`
SHA-256 was
`e0e34583b4c00f6a2a3a5669ab611b9c5a69f555f10d04036df1d2c4383cb8fb`
before and after this run. Each exact N64, attribute-free IR cell above was
run with `-vmi-to-vpto -verify-each` and with
`-vmi-lower-unified-to-legacy -vmi-to-vpto -verify-each`. Both passes exited
zero for all 12; **five complete VPTO outputs are byte-identical and seven
differ**. This revises the first proposed batch below.

The graph notation retains ordered physical operations. `M8/M16` is one
`pset_b8/b16 "PAT_ALL"`; `V(X>Y,p)` is one `vcvt` from physical element
type X to Y with `part=p`; `B(X>Y)` is a `vbitcast` on that physical chunk.
`[steps] E/O` repeats the bracketed steps in `EVEN`, then `ODD` order;
`[steps] P0..P3` repeats them in that order. Each `M` precedes all
conversions and is shared. There is no physical `rnd` or `sat`. The
function source/result chunk signatures are 1x`256x8` to 2x`128x16`
for 8->16 `c->d2`, 1x`256x8` to 4x`64x32` for 8->32 `c->d4`, and
1x`128x16` to 2x`64x32` for 16->32 `c->d2`; corresponding `lsK->c`
forms have one source and one result chunk of those types. The spelling
inside `V` or `B` identifies any signed/unsigned/signless physical view.

| Pair, layout | Bytes | Direct ordered graph | Legacy ordered graph |
| --- | :---: | --- | --- |
| `ui8->i16 c->d2` | equal | `M8; [V(ui8>ui16,p), B(ui16>i16)] E/O` | Same |
| `ui8->i32 c->d4` | equal | `M8; [V(ui8>ui32,p), B(ui32>i32)] P0..P3` | Same |
| `ui16->i32 c->d2` | equal | `M16; [V(ui16>ui32,p), B(ui32>i32)] E/O` | Same |
| `i16->ui32 ls2->c` | equal | `M16; V(i16>ui32,EVEN)` | Same |
| `i16->i32 ls2->c` | equal | `M16; V(i16>i32,EVEN)` | Same |
| `i8->ui16 c->d2` | different | `M8; [B(i8>si8), V(si8>si16,p), B(si16>ui16)] E/O` | `M8; [B(i8>ui8), V(ui8>ui16,p)] E/O` |
| `i8->i16 c->d2` | different | `M8; [B(i8>si8), V(si8>si16,p), B(si16>i16)] E/O` | `M8; [B(i8>ui8), V(ui8>ui16,p), B(ui16>i16)] E/O` |
| `i8->i16 ls2->c` | different | `M8; B(i8>si8), V(si8>si16,EVEN), B(si16>i16)` | `M8; V(i8>i16,EVEN)` |
| `i8->i32 c->d4` | different | `M8; [V(i8>i32,p)] P0..P3` | `M8; [B(i8>ui8), V(ui8>ui32,p), B(ui32>i32)] P0..P3` |
| `i8->i32 ls4->c` | different | `M8; B(i8>si8), V(si8>si32,P0), B(si32>i32)` | `M8; V(i8>i32,P0)` |
| `i16->ui32 c->d2` | different | `M16; [B(i16>si16), V(si16>si32,p), B(si32>ui32)] E/O` | `M16; [B(i16>ui16), V(ui16>ui32,p)] E/O` |
| `i16->i32 c->d2` | different | `M16; [B(i16>si16), V(si16>si32,p), B(si32>i32)] E/O` | `M16; [B(i16>ui16), V(ui16>ui32,p), B(ui32>i32)] E/O` |

The differences are physical-view changes, not textual renaming: direct
uses signed `vcvt` on several signless inputs while legacy uses unsigned
`vcvt` or a signless row. A bitcast after a widening conversion cannot by
itself establish the same numerical result. No simulator or value-level
comparison was run, so the seven differing cells are not byte-equivalence
backed TD candidates.

### Seven-count extension of the five equal cells

That pre-tightening binary and the same pass sequences were applied to the
five equal pairs
above at every N=`1/2/4/8/64/128/256`, keeping their observed layouts and
all optional attributes omitted. **31/35 cells complete through both
paths and have byte-identical full VPTO; four fail through both paths.**
There is no direct/legacy divergence at any tested N. All successful
graphs have exactly one `PAT_ALL` mask of source granularity, no physical
`rnd`/`sat`, and the following ordered operations and arities:

| Pair, layout | Complete and equal N | Both fail N | Source->result chunks, ordered graph |
| --- | --- | --- | --- |
| `ui8->i16 c->d2` | 2/4/8/64/128/256 | 1 | 1->2 throughout; `M8; [V(ui8>ui16,p), B(ui16>i16)] E/O` |
| `ui8->i32 c->d4` | 4/8/64/128/256 | 1/2 | 1->4 throughout; `M8; [V(ui8>ui32,p), B(ui32>i32)] P0..P3` |
| `ui16->i32 c->d2` | 2/4/8/64/128/256 | 1 | 1->2 through N128, 2->4 at N256; `M16; [V(ui16>ui32,p), B(ui32>i32)]` in part-major order |
| `i16->ui32 ls2->c` | 1/2/4/8/64/128/256 | none | 1->1 through N64, 2->2 at N128, 4->4 at N256; `M16`, then one `V(i16>ui32,EVEN)` per chunk; no bitcast |
| `i16->i32 ls2->c` | 1/2/4/8/64/128/256 | none | Same arity; `M16`, then one `V(i16>i32,EVEN)` per chunk; no bitcast |

For `ui16->i32 c->d2`, the part order is `EVEN,ODD` through N128 and
`EVEN,EVEN,ODD,ODD` at N256, with one result bitcast after each leaf.
The physical chunk types are `256xui8` to `128xui16` plus an `128xi16`
bitcast for the first pair; `256xui8` to `64xui32` plus `64xi32` for the
second; `128xui16` to `64xui32` plus `64xi32` for the third; and
`128xi16` to `64xui32` or `64xi32` for the final two. The four failures
report `failed to apply conversion patterns` in both routes. They are
shape thresholds for these layouts, not a rejection of the retained pair.

Recheck the three still-legal pairs from the authority worktree;
`physical_graph` is the parser already used by the checked-in dense widening
probe. The current `pto-test-opt` SHA-256 is
`8434c29d348e4676a15a4230e5d9f7811d4bb7ca0c89d5132f11165897f95f06`.
It yields 17 equal cells, four failures at the small-count thresholds, and
zero differences. The command prints status, byte equality, complete
physical operation order, parts, chunk types, and arity for every N:

```sh
python3 - <<'PY'
import importlib.util
from pathlib import Path
import subprocess

path = Path('docs/designs/rulebase-td-skeleton/process/probe-vcvt-integer-widening.py')
spec = importlib.util.spec_from_file_location('widen_probe', path)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
binary = Path('../../../build-recon/tools/pto-test-opt/pto-test-opt').resolve()
cases = [('ui8', 'i16', 'cd2'), ('ui8', 'i32', 'cd4'),
         ('ui16', 'i32', 'cd2')]
for source, result, layout in cases:
    for count in probe.COUNTS:
        ir = probe.make_vmi_ir(source, result, count, layout).encode()
        routes = [('-vmi-to-vpto', '-verify-each'),
                  ('-vmi-lower-unified-to-legacy', '-vmi-to-vpto', '-verify-each')]
        runs = [subprocess.run([str(binary), '-', *flags], input=ir,
                               capture_output=True, check=False) for flags in routes]
        label = (source, result, layout, count)
        if any(run.returncode for run in runs):
            print(label, 'failed', [run.returncode for run in runs])
            continue
        graph = probe.physical_graph(runs[0].stdout.decode())
        print(label, 'equal' if runs[0].stdout == runs[1].stdout else 'DIFF',
              len(graph['source_chunks']), len(graph['result_chunks']),
              graph['ops'], [(v['part'], v['source'], v['result'])
                             for v in graph['vcvt']])
PY
```

The following command documents how the 12 B cells were compared with the
pre-tightening binary. It is **not runnable against the current verifier**:
the `i8/i16`-source rows now fail verification. It printed complete ordered
physical-op lines for each path and compared the **entire** VPTO stdout,
including signatures and returns:

```sh
sha256sum ../../../build-recon/tools/pto-test-opt/pto-test-opt
python3 - <<'PY'
import importlib.util
from pathlib import Path
import subprocess

probe_path = Path('docs/designs/rulebase-td-skeleton/process/probe-vcvt-type-attribute-inventory.py')
spec = importlib.util.spec_from_file_location('vcvt_probe', probe_path)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
binary = Path('../../../build-recon/tools/pto-test-opt/pto-test-opt').resolve()
cases = [
    ('ui8', 'i16', 'cd2'), ('ui8', 'i32', 'cd4'),
    ('ui16', 'i32', 'cd2'), ('i16', 'ui32', 'ls2c'),
    ('i16', 'i32', 'ls2c'), ('i8', 'ui16', 'cd2'),
    ('i8', 'i16', 'cd2'), ('i8', 'i16', 'ls2c'),
    ('i8', 'i32', 'cd4'), ('i8', 'i32', 'ls4c'),
    ('i16', 'ui32', 'cd2'), ('i16', 'i32', 'cd2'),
]
for source, result, layout in cases:
    ir = probe.make_ir(source, result, '', layout).encode()
    outputs = []
    for passes in (('-vmi-to-vpto', '-verify-each'),
                   ('-vmi-lower-unified-to-legacy', '-vmi-to-vpto', '-verify-each')):
        run = subprocess.run([str(binary), '-', *passes], input=ir,
                             capture_output=True, check=True)
        outputs.append(run.stdout)
    print(source, result, layout, 'equal' if outputs[0] == outputs[1] else 'different')
    for route, output in zip(('direct', 'legacy'), outputs):
        print(route, *[line.strip() for line in output.decode().splitlines()
                       if ' = pto.' in line], sep='\n  ')
PY
sha256sum ../../../build-recon/tools/pto-test-opt/pto-test-opt
```

## Graph families and trial batches

The N64 artifact counts one physical `vcvt` for a successful `ls2/ls4->c`,
two for `c->d2`, or four for `c->d4`. The
[direct emitter](../../../../lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp)
at lines 2975-3029 and 3254-3300 normalizes unsigned/signless or signed
physical views with `vbitcast` when needed. Its factor plans at lines
3099-3158 and 3379-3415 select `EVEN,ODD` for 2x and `P0..P3` for
4x, with one source-width mask; the dense-lane plans select one `EVEN`
or `P0`. Thus each candidate needs a spelling-specific bitcast check,
not merely the matching `vcvt` count. The [physical contract](../../../../lib/PTO/IR/VPTO/vcvt/VPTOVcvtInternal.h)
does not directly enumerate every cross-signedness pair; successful paths
can use signed or unsigned physical aliases.

1. The **17 byte-identical cells** from `ui8->i16`, `ui8->i32`, and
   `ui16->i32` in the five-pair seven-count extension have exact trial TD
   roots and a [focused comparison](../../../../test/lit/vmi_new/vmi_to_vpto_vcvt_unsigned_signless_widen_matrix_trial.pto).
   The other 14 successful cells have signless `i16` sources
   and are historical evidence, not candidates. Preserve the N1/N2 shape
   exclusions and the N256 arity change for `ui16->i32`; other layouts
   still need their own scan. The seven divergent B N64 cells likewise
   have signless sources and are now rejected by the verifier; two
   successful historical compiler paths do not provide an interchangeable
   oracle.
2. Treat the **22 D N64 cells** as a separate direct-oracle batch. Include
   the fully captured 18-cell `si16->ui32` family, with its straight and
   bitcast-result graphs, and extend count/layout probes for the other
   pairs before adding TD rows. There is no legacy shadow for these cells.
3. Isolate the **one L cell** (`i8->ui32 c->d4`) for route analysis. Capture
   its legacy graph and check whether an exact PDLL graph is legal without
   changing source signedness or numerical meaning. Do not infer its graph
   from the direct-only `ls4->c` cell.

The [legacy dispatcher](../../../../lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp)
at lines 319-366 selects `extsi` only for explicitly signed sources;
unsigned and signless sources select `extui`. The selected legacy op has
its own result-type contract, so the source dispatch alone cannot predict
the successful result spellings. The
[group-slot graph audit](vcvt-group-slot-physical-graphs.md)
contains only the six widening pairs already in TD, so it contributes no
additional measured cell for these 21 pairs. Every cell here has a
pre-assigned layout; the trial JSON is not consumed as an allocator candidate
table, and no automatic layout-selection claim follows.
