<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Noncanonical builtin FP8 narrowing: registered-path audit

This read-only audit ran in the authority worktree on the existing
`../../../build-recon/tools/pto-test-opt/pto-test-opt` binary, SHA-256
`4394a3bd367265cc2e7bc1a125d5f3654675398e8136b5ca7d075351fe5c64e1`
before and after the scan. It uses the registered legacy path through
complete VPTO with `-verify-each`; it is compiler-IR evidence, not a
direct-pass, PDLL-trial, allocator, numerical, or device result. Inputs have
pre-assigned layouts and a returned unified `pto.vmi.vcvt` root.

The 12 pairs are each of `f32/f16/bf16` to `f8E4M3`, `f8E4M3FNUZ`,
`f8E4M3B11FNUZ`, or `f8E5M2FNUZ`. For each pair, N is
`1/2/4/8/64/128/256`, `saturate="SAT"`, and rounding is omitted or
explicit `R/A/H/Z`: **420 cells**. The only tested relation is
`contiguous -> contiguous, lane_stride=4` for f32, or lane stride 2 for
f16/bf16. The companion [canonical audit](vcvt-fp8-narrow-exact-matrix.md)
and [trial TD](../../../../lib/PTO/Transforms/VMIToVPTO/VMICvtTrialPatterns.td)
bind `f8E4M3FN` or `f8E5M2` destinations on these relations.

## Outcome and graph comparison

| Source | Tested rounding per destination and N | Complete | Failed | Physical graph and arity |
| --- | --- | ---: | ---: | --- |
| `f32` | omitted, R, A, H, Z | 140 | 0 | One `pset_b32 PAT_ALL`, then P0 `vcvt` per chunk; 1->1 at N1..64, 2->2 at N128, 4->4 at N256 |
| `f16` | omitted, R, A, H, Z | 112 | 28 | One `pset_b16 PAT_ALL`, then EVEN `vcvt` per chunk; 1->1 at N1..128, 2->2 at N256 |
| `bf16` | omitted, R, A, H, Z | 112 | 28 | Same b16/EVEN arity and op roles with bf16 physical source chunks |
| **Total** | | **364** | **56** | |

Every failed cell is explicit `H` from f16 or bf16, at every N and
destination. Its first physical diagnostic is `'pto.vcvt' op rnd attr is not
valid for this vcvt type pair`. No count/layout failure occurred for the
other modes. All successful leaves have physical `sat=SAT` and `rnd` equal
to the explicit mode, or `R` when omitted. Omitted and explicit `R` produce
byte-identical complete VPTO for all 84 pair/N signatures.

For each successful noncanonical cell, the corresponding canonical result
is `f8E4M3FN` for the three E4 forms or `f8E5M2` for `f8E5M2FNUZ`.
Replacing only the result type spelling in the noncanonical complete VPTO
text makes it byte-identical to the canonical text in **364/364 cells**.
This includes the function chunk signature, ordered SSA operations and
returns, mask literal/granularity, P0 or EVEN part, physical `rnd/sat`, and
chunk arity. The physical source chunks are `64xf32`, `128xf16`, or
`128xbf16` and the result chunks are `256x<destination>`; there are no
additional interleave, merge, or bitcast operations on this relation.

Thus the existing `FP8NarrowF32` and `FP8NarrowB16` graph bodies and
default/explicit-rounding modes are structurally reusable. The current
[TD multiclasses](../../../../lib/PTO/Transforms/VMIToVPTO/VMICvtTrialPatterns.td)
at lines 312-348 parameterize the destination, but their instantiated
rows at lines 366-388 bind only canonical E4/E5. These 12 pairs need
**distinct exact destination-type signatures** for the opt-in trial; an
existing canonical row cannot match a different builtin FP8 spelling.
The observed graph identity does not establish value-level equivalence
between FP8 formats or prove trial matching for new signatures.

## Reproduce

Run from the authority worktree. The inline program reuses the checked-in
[probe](probe-vcvt-fp8-narrow-matrix.py) for IR construction and its full
legacy pass list. It keeps all VPTO text in memory and writes no files:

```sh
sha256sum ../../../build-recon/tools/pto-test-opt/pto-test-opt
python3 - <<'PY'
import concurrent.futures
import importlib.util
from collections import Counter
from pathlib import Path
import subprocess

path = Path('docs/designs/rulebase-td-skeleton/process/probe-vcvt-fp8-narrow-matrix.py')
spec = importlib.util.spec_from_file_location('fp8_probe', path)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
binary = Path('../../../build-recon/tools/pto-test-opt/pto-test-opt').resolve()
canonical = {'f8E4M3': 'f8E4M3FN',
             'f8E4M3FNUZ': 'f8E4M3FN',
             'f8E4M3B11FNUZ': 'f8E4M3FN',
             'f8E5M2FNUZ': 'f8E5M2'}
cells = [(source, destination, n, mode)
         for source in ('f32', 'f16', 'bf16')
         for destination in canonical
         for n in probe.COUNTS
         for mode in (None, 'R', 'A', 'H', 'Z')]

def lower(source, destination, n, mode):
    stride = 4 if source == 'f32' else 2
    ir = probe.make_ir(source, destination, n, 'contiguous',
                       f'contiguous, lane_stride = {stride}', mode, 'SAT')
    return subprocess.run((str(binary), *probe.PASSES), input=ir,
                          text=True, capture_output=True, timeout=30,
                          check=False)

def check(cell):
    source, destination, n, mode = cell
    result = lower(*cell)
    if result.returncode:
        return cell, False, False, result.stderr
    reference = lower(source, canonical[destination], n, mode)
    assert reference.returncode == 0, (cell, reference.stderr)
    equal = result.stdout.replace(destination, canonical[destination]) == reference.stdout
    return cell, True, equal, result.stdout

with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
    rows = list(pool.map(check, cells))
assert len(rows) == 420
print('status', Counter((cell[0], ok) for cell, ok, _, _ in rows))
print('canonical normalized equal', sum(ok and equal for _, ok, equal, _ in rows))
print('failed modes', Counter((cell[0], cell[3]) for cell, ok, _, _ in rows if not ok))
assert sum(ok for _, ok, _, _ in rows) == 364
assert all(equal for _, ok, equal, _ in rows if ok)
assert all(cell[0] != 'f32' and cell[3] == 'H'
           for cell, ok, _, _ in rows if not ok)
by_cell = {cell: output for cell, ok, _, output in rows if ok}
assert all(by_cell[(s, d, n, None)] == by_cell[(s, d, n, 'R')]
           for s in ('f32', 'f16', 'bf16') for d in canonical
           for n in probe.COUNTS)
PY
sha256sum ../../../build-recon/tools/pto-test-opt/pto-test-opt
```

This scope fixes `SAT` and the three stated layouts. The existing canonical
trial tested both `SAT` and `NOSAT`, but this audit does not transfer its
`NOSAT` result to noncanonical spellings. It does not cover d2/d4/c->c
relations, `pmode`, a live consumer, automatic layout assignment, default
lowering replacement, or simulator/NPU numerical behavior.
