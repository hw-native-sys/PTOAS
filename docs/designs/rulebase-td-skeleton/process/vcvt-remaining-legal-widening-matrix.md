<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Remaining legal integer widening matrix

This audit covers the nine integer widening type pairs accepted by the current
`vcvt` verifier but lacking a TD witness before the `si16->ui32` trial batch.
The binary was `build-recon/tools/pto-test-opt/pto-test-opt`, SHA-256
`883af6b6d906b9d8e771ec10428ad233a6d2704675d7036ead3c4646529b6b1e`.
Each pair was tested at N=1/2/4/8/64/128/256 with omitted optional
attributes and three pre-assigned layout relations. The direct command was
`pto-test-opt - -vmi-to-vpto -verify-each`; legacy prepended
`-vmi-lower-unified-to-legacy`. Success means complete VPTO with no residual
`pto.vmi` op. It does not establish numerical or device execution.

`A=1/2/4/8/64/128/256`, `B=2/4/8/64/128/256`, and
`C=4/8/64/128/256`. Every listed success is **direct-only**; legacy
completed none of the 189 tested cells. An empty entry failed both routes.

| Pair | `c->d2` / `c->d4` | `ls2->c` / `ls4->c` | `d2->d4` / `d4->c` | Direct successes |
| --- | :---: | :---: | :---: | ---: |
| `si8->ui16` | B | A | C | 18 |
| `si8->i16` | B | A | C | 18 |
| `ui8->si16` | B | | C | 11 |
| `si8->ui32` | | A | | 7 |
| `si8->i32` | C | A | | 12 |
| `ui8->si32` | C | | | 5 |
| `si16->ui32` | B | A | C | 18 |
| `si16->i32` | B | A | C | 18 |
| `ui16->si32` | B | | C | 11 |
| **Total** | | | | **118** |

The first and third layout columns use the 2x relation for an 8->16 or
16->32 pair, and the 4x relation for an 8->32 pair. The other 71 cells
failed both routes. Successful graphs each have one source-width `PAT_ALL`
mask and no physical `rnd` or `sat`. The split relations use EVEN/ODD or
P0..P3 parts; output bitcasts are required for most cross-signedness
destinations. `si16->ui32` has 18 direct-only successes, consistent with
the earlier [exact widening audit](vcvt-integer-widening-exact-matrix.md).
This matrix is a candidate inventory, not a claim that every pair has a
complete TD lowering or that the allocator selects these layouts.

Reproduce the status matrix from the authority worktree:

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
cases = [
    ('si8', 'ui16'), ('si8', 'i16'), ('ui8', 'si16'),
    ('si8', 'ui32'), ('si8', 'i32'), ('ui8', 'si32'),
    ('si16', 'ui32'), ('si16', 'i32'), ('ui16', 'si32'),
]
for source, result in cases:
    layouts = ('cd2', 'ls2c', 'd2d4') if result.endswith('16') or source.endswith('16') else ('cd4', 'ls4c', 'd4c')
    for layout in layouts:
        for count in probe.COUNTS:
            if layout == 'd4c':
                src_type = f'!pto.vmi.vreg<{count}x{source}, #pto.vmi.layout<deinterleaved = 4>>'
                dst_type = f'!pto.vmi.vreg<{count}x{result}, #pto.vmi.layout<contiguous>>'
                ir = (f'module {{ func.func @probe(%x: {src_type}) -> {dst_type} {{ '
                      f'%y = pto.vmi.vcvt %x : {src_type} -> {dst_type} '
                      f'return %y : {dst_type} }} }}')
            else:
                ir = probe.make_vmi_ir(source, result, count, layout)
            flags = (('-vmi-to-vpto', '-verify-each'),
                     ('-vmi-lower-unified-to-legacy', '-vmi-to-vpto', '-verify-each'))
            runs = [subprocess.run([str(binary), '-', *route], input=ir,
                                   text=True, capture_output=True, timeout=30)
                    for route in flags]
            print(source, result, layout, count,
                  tuple(run.returncode == 0 for run in runs))
PY
```
