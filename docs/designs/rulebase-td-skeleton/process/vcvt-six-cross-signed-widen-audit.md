<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Six cross-signed integer widening pairs: measured boundary

## Authority and reproduction

Measured on 2026-10-13 in `port-upgrade-recon` at `8226923ca531fc891e442ca921ea22a4fefb0c66`.
The existing `build-recon/tools/pto-test-opt/pto-test-opt` binary was **not rebuilt**;
SHA-256: `1c5a20586ce07d9764f05bb6fa0f19730ec049a5971f44ee30bae14634044a57`.
The six pairs below have no matching `VCvtTrialPattern` entries in
`lib/PTO/Transforms/VMIToVPTO/VMICvtTrialPatterns.td`. The measured successful
graphs are from the current direct C++ lowering, **not evidence that a TD/PDLL
rule works**. Even with `-vmi-to-vpto=vmi-parts-trial=true`, representative
successful cells emitted the same graph without a `[VMIPartsTrial]` trace:
`VMIToVPTOPatternInternals9.cpp:80-91` registers both pattern sets and permits
the ordinary conversion to match.

The experiment imports the checked-in `probe-vcvt-integer-widening.py:21-82`,
adds the `d4c` layout, and runs each pair at `N={1,2,4,8,64,128,256}` across
all nine 2x or eleven 4x sampled layouts. Run this complete probe from the
authority worktree root; it writes every input IR, status, stderr, and stdout
to `/tmp/ptoas-six-widen-scan-verify.jsonl`:

```sh
python3 - <<'PY'
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import itertools
import json
from pathlib import Path
import subprocess

repo = Path.cwd()
binary = (repo / '../../../build-recon/tools/pto-test-opt/pto-test-opt').resolve()
source = repo / 'docs/designs/rulebase-td-skeleton/process/probe-vcvt-integer-widening.py'
spec = importlib.util.spec_from_file_location('widen_probe', source)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
probe.LAYOUTS['d4c'] = ('deinterleaved = 4', 'contiguous')
pairs = (('si8', 'ui16'), ('si8', 'i16'), ('ui8', 'si16'),
         ('si8', 'ui32'), ('si8', 'i32'), ('ui8', 'si32'))
routes = {'direct': ('-vmi-to-vpto', '-verify-each'),
          'legacy': ('-vmi-lower-unified-to-legacy',
                     '-vmi-to-vpto', '-verify-each')}
cells = [(src, dst, n, layout) for src, dst in pairs for n, layout in
         itertools.product(probe.COUNTS,
             probe.LAYOUT_SETS['w2'] if dst.endswith('16') else
             (*probe.LAYOUT_SETS['w4'], 'd4c'))]

def run(cell):
    src, dst, n, layout = cell
    ir = probe.make_vmi_ir(src, dst, n, layout)
    row = {'pair': f'{src}->{dst}', 'count': n, 'layout': layout, 'ir': ir}
    for name, flags in routes.items():
        result = subprocess.run((str(binary), '-', *flags), input=ir,
                                capture_output=True, text=True, check=False,
                                timeout=30)
        row[name] = {'exit': result.returncode, 'stderr': result.stderr,
                     'stdout': result.stdout}
    if row['direct']['exit'] == 0:
        output = row['direct']['stdout']
        assert 'pto.vmi.' not in output
        assert 'unrealized_conversion_cast' not in output
        assert output.count('pto.pset_b8') == 1
    return row

with ThreadPoolExecutor(max_workers=12) as pool:
    rows = list(pool.map(run, cells))
with Path('/tmp/ptoas-six-widen-scan-verify.jsonl').open('w') as stream:
    for row in rows:
        stream.write(json.dumps(row) + '\n')
for src, dst in pairs:
    selected = [row for row in rows if row['pair'] == f'{src}->{dst}']
    print(f'{src}->{dst}: cells={len(selected)}, '
          f'direct={sum(row["direct"]["exit"] == 0 for row in selected)}, '
          f'legacy={sum(row["legacy"]["exit"] == 0 for row in selected)}')
PY
```

For every cell it captured input IR, exit status, stderr, and stdout for
`pto-test-opt - -vmi-to-vpto -verify-each` (direct) and
`pto-test-opt - -vmi-lower-unified-to-legacy -vmi-to-vpto -verify-each`
(legacy). The first and repeated 420-row JSONL files compared byte for byte.
The result summary was:

```text
pair          cells  direct  legacy
si8->ui16       63      18       0
si8->i16        63      18       0
ui8->si16       63      11       0
si8->ui32       77      13       0
si8->i32        77      18       0
ui8->si32       77      11       0
total          420      89       0
```

Each counted direct success had `returncode == 0`, exactly one `pto.pset_b8`,
and stdout containing neither `pto.vmi.` nor `unrealized_conversion_cast`.
The following independent check over the captured output returned no rows:

```sh
jq -r 'select(.direct.exit==0) |
  select((.direct.stdout|contains("pto.vmi.")) or
         (.direct.stdout|contains("unrealized_conversion_cast")) or
         ((.direct.stdout|split("pto.pset_b8")|length-1)!=1)) |
  [.pair,.layout,.count] | @tsv' /tmp/ptoas-six-widen-scan-verify.jsonl
```

## Exact successful cells and physical graphs

`c` means contiguous, `dK` deinterleaved K, and `lsK` contiguous with
`lane_stride=K`. Let `A={1,2,4,8,64,128,256}`,
`B={2,4,8,64,128,256}`, and `C={4,8,64,128,256}`.
An unlisted sampled relation failed direct lowering.

| VMI pair | Successful relation and N | Physical `vcvt` parts and output view |
| --- | --- | --- |
| `si8->ui16` | `ls2->c`: A; `c->d2`: B; `d2->d4`: C | `EVEN` per source chunk; `EVEN,ODD`; `EVEN,EVEN,ODD,ODD`; every `si16` result bitcast to `ui16` |
| `si8->i16` | same as above | same parts; every `si16` result bitcast to signless `i16` |
| `ui8->si16` | `c->d2`: B; `d2->d4`: C | `EVEN,ODD`; `EVEN,EVEN,ODD,ODD`; every `ui16` result bitcast to `si16` |
| `si8->ui32` | `ls4->c`: A; `ls2->d2`: B | `P0` per source chunk; `P0,P2` (N256: `P0,P0,P2,P2`); every `si32` result bitcast to `ui32` |
| `si8->i32` | `ls4->c`: A; `ls2->d2`: B; `c->d4`: C | same `P0`/`P0,P2` views; `c->d4` emits `P0,P1,P2,P3` directly as `i32` |
| `ui8->si32` | `ls2->d2`: B; `c->d4`: C | `P0,P2` (N256: `P0,P0,P2,P2`); `P0,P1,P2,P3`; every `ui32` result bitcast to `si32` |

All listed leaves use `pto.pset_b8 "PAT_ALL"`, `!pto.mask<b8>`, and full
2048-bit physical source/result registers; no leaf has `rnd` or `sat`.
For `ls4->c`, N128 uses two source/result chunks and N256 four. For
`ls2->d2`, N256 uses two source chunks and four result chunks, ordered by
part first, then source chunk: `P0(arg0),P0(arg1),P2(arg0),P2(arg1)`.
For `d2->d4`, the order is `EVEN(arg0),EVEN(arg1),ODD(arg0),ODD(arg1)`.
These orders and return connections were read from the complete VPTO stdout,
for example `si8->ui32, ls2d2, N256` and `ui8->si32, cd4, N4` in the JSONL.

The earlier `vcvt-remaining-legal-widening-matrix.md` only sampled three
relations per pair. Its 4x counts of 7/12/5 omitted the successful
`ls2->d2` relation: six additional direct cells for each 4x pair. Its tested
`d4->c` relation remains unsuccessful in this expanded scan. The earlier
`vcvt-integer-widening-exact-matrix.md` correctly excluded direct physical
cross-signedness `vcvt` rows, but that exclusion does **not** preclude the
measured signed/unsigned physical `vcvt` followed by `pto.vbitcast`.

## Failure boundary and next gate

All 420 legacy attempts exited 1 before VPTO graph emission. `si8` sources
produced the `pto.vmi.extsi` verifier error "requires signed integer source
and result element types"; `ui8` sources produced the `pto.vmi.extui` error
"requires unsigned or signless integer source and result element types".
Of the 331 direct failures, 312 reported `failed to apply conversion
patterns`. The other 19 reported physical `'pto.vcvt' op unsupported vcvt
source/result element type pair`: all seven `ui8->si16, ls2->c` cells, all
seven `ui8->si32, ls4->c` cells, and five `si8->ui32, c->d4` cells at N=C.
Therefore those 19 cannot be classified as simple pattern gaps. Shape
failures include N1 for `c->d2`/`ls2->d2`, N1/2 for `d2->d4`/`c->d4`,
and all sampled `d4->c`. These are observations for pre-assigned layouts,
not a complete allocator support claim.

The reusable PDLL graph fragments already include `WidenUnsignedViewSplitTwo/Four`
and `WidenUnsignedViewP0123Four` (`VMIParts4Trial.pdll:662-714`) as well as
plain signed/unsigned widening fragments (`VMIParts4Trial.pdll:268-369`).
An exact graph review divides the 89 direct successes into three implementation
groups. **21** can use existing rewrites without changing a graph: the 11
`ui8->si16` split cells use the two unsigned-view split rewrites, five
`ui8->si32 c->d4` cells use `WidenUnsignedViewP0123Four`, and five
`si8->i32 c->d4` cells use `WidenFP8Four`. Another **22** `si8->ui16/i16`
split cells have the existing signed-view graph shape, but
`SignedIntPartType` currently handles only 32-bit results; it needs a
16-bit case. The remaining **46** cells require three reusable view-graph
families: dense `EVEN`, dense `P0`, and part-major `P0/P2`. This is a graph
reuse analysis, not a successful trial witness.
Their existence does not make the six absent TD rows valid: graph types,
bitcast directions, source ordering, and each root's exact layout still need
new TD/PDLL witnesses. The next gate is to add one real root and its physical
view graph, run the trial with a nonempty `[VMIPartsTrial]` trace, then require
byte-identical direct/trial VPTO and negative boundary tests. Numerical
equivalence and device execution remain **unverified** by this audit.
