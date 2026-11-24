<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# `f16/bf16` to integer `vcvt`: exact dense matrix

## Authority and scope

Measured on 2026-10-13 in the `port-upgrade-recon` worktree at `8226923ca`,
with the existing `.work/build-recon/tools/pto-test-opt/pto-test-opt` binary.
Its SHA-256 was `1c5a20586ce07d9764f05bb6fa0f19730ec049a5971f44ee30bae14634044a57`
at the first scan and `70f0b4173178a97b3573fca1e679ce3fbd4fed2a9b2e372b0c18b270db07d873`
when the reproduction block was first run. Another concurrent task rebuilt
the shared binary; this audit did not rebuild it. Both snapshots produced
the reported status and attribute results. The three pairs are `f16->i8`, `f16->si32`, and
`bf16->si32`. The unified verifier requires `SAT` or `NOSAT` for the first
and third pairs, and forbids saturation for `f16->si32`; all three permit
omitted rounding or explicit `R/A/F/C/Z`. It accepts omitted `pmode` or
`pmode="zero"`. These are verifier contracts, not lowering promises.
The three pairs are recorded as lacking TD witnesses in
`vcvt-retained-pair-td-gap-inventory.md`; this note is an audit input, not
a TD, PDLL, or test change.

The base matrix uses every legal saturation spelling with omitted rounding
and pmode, at `N={1,2,4,8,64,128,256}` and ten pre-assigned ordinary layout
pairs: `c->c`, `c->d2`, `ls2->c`, `d2->c`, `c->ls2`, `c->d4`, `c->ls4`,
`d2->d2`, `ls2->ls2`, `d4->d4`. Here `c` is contiguous, `dK` is
deinterleaved by K, and `lsK` is contiguous with lane stride K. Each of the
350 base cells runs direct `-vmi-to-vpto -verify-each` and legacy
`-vmi-lower-unified-to-legacy -vmi-to-vpto -verify-each` separately. All 350
inputs pass the unified verifier. Success additionally requires that the output
contain neither residual `pto.vmi.` nor `unrealized_conversion_cast`. For each
of the 131 cells where either path
lowers, the probe also tries the five explicit rounding values and omitted
rounding with `pmode="zero"`: 786 additional cells, or 917 including the
131 active base cells. The latter mode is tested only at those 131 cells.

## Exact lowering status

In this table, `D` means direct success, `L` legacy success, `DL` both, and
`-` neither; unlisted layout/N cells are `-`. `A` means all seven N values,
and `B` means `2/4/8/64/128/256`. Both legal saturation values have the same
status matrix for their pair.

| Pair | Layout and N | Status | Per-saturation totals over 70 cells |
| --- | --- | --- | --- |
| `f16->i8` (`SAT` or `NOSAT`) | `c->ls2`: A; `d2->c`: B | `L` | `L=13`, `-=57` |
| `f16->si32` (no saturation) | `c->d2`: B; `ls2->c`: A | `DL` | `DL=13`, `D=22`, `-=35` |
| `f16->si32` | `c->c`: 1/2/4/8/64; `d2->d2`: 1/2/4/8/64/128; `ls2->ls2`: 1/2/4/8; `d4->d4`: A | `D` | same 70 cells |
| `bf16->si32` (`SAT` or `NOSAT`) | `c->d2`: B; `ls2->c`: A | `DL` | `DL=13`, `D=22`, `-=35` |
| `bf16->si32` | `c->c`: 1/2/4/8/64; `d2->d2`: 1/2/4/8/64/128; `ls2->ls2`: 1/2/4/8; `d4->d4`: A | `D` | same 70 cells |

Totals across saturation spellings: 26 legacy-only, 39 both-path, 66
direct-only, and 219 both-fail base cells. Every both-path success has
**byte-identical complete VPTO output**, including signature, operation
order, operands, types, attributes, and return. Explicit rounding or
`pmode="zero"` changes none of the 131 success statuses; all 273 both-path
attribute trials also have byte-identical output. The 917 trials comprise
182 legacy-only, 273 both-path, and 462 direct-only successes. At each
successful cell, omitted rounding and explicit `R` produce identical output;
so do omitted pmode and explicit `zero`. Other rounding modes change the
physical `rnd` to the corresponding token.

## Physical graph families

Each successful graph uses one `pto.pset_b16 "PAT_ALL"` and full physical
`!pto.vreg<128xf16/bf16>` source, `!pto.mask<b16>` for every `vcvt` leaf.
Each `f16/bf16->si32` leaf produces `!pto.vreg<64xsi32>`; each `f16->i8`
leaf produces `!pto.vreg<256xi8>`. Every leaf carries `rnd=R` by default,
or the selected explicit rounding. `f16->si32` has no physical `sat`;
the other two carry exactly the selected `SAT` or `NOSAT`. No successful
graph contains bitcast or interleave operations. The ordered parts and
physical input/output chunk arity are:

| Pair/layout | N | Input->output chunks | Ordered operations after `pset_b16` / `vcvt` parts |
| --- | --- | --- | --- |
| `f16->i8 c->ls2` | 1/2/4/8/64/128 | 1->1 | `EVEN` |
| `f16->i8 c->ls2` | 256 | 2->2 | `EVEN,EVEN` |
| `f16->i8 d2->c` | B | 2->1 | `pset_b8`, `EVEN,ODD`, `vor` (with `b8` mask) |
| `f16/bf16->si32 c->c` | 1/2/4/8/64 | 1->1 | `EVEN` |
| `f16/bf16->si32 c->d2` | 2/4/8/64/128 | 1->2 | `EVEN,ODD` |
| `f16/bf16->si32 c->d2` | 256 | 2->4 | `EVEN,EVEN,ODD,ODD` |
| `f16/bf16->si32 ls2->c` | 1/2/4/8/64 | 1->1 | `EVEN` |
| `f16/bf16->si32 ls2->c` | 128 | 2->2 | `EVEN,EVEN` |
| `f16/bf16->si32 ls2->c` | 256 | 4->4 | `EVEN` x4 |
| `f16/bf16->si32 d2->d2` | 1 | 1->1 | `EVEN` |
| `f16/bf16->si32 d2->d2` | 2/4/8/64/128 | 2->2 | `EVEN,EVEN` |
| `f16/bf16->si32 ls2->ls2` | 1/2/4/8 | 1->1 | `EVEN` |
| `f16/bf16->si32 d4->d4` | 1 | 1->1 | `EVEN` |
| `f16/bf16->si32 d4->d4` | 2 | 2->2 | `EVEN,EVEN` |
| `f16/bf16->si32 d4->d4` | 4/8/64/128/256 | 4->4 | `EVEN` x4 |

The `f16->i8` graph is a **legacy oracle only**. Direct lowering fails at
all 70 base layouts for either saturation value; at `c->ls2 N64`, its
physical `pto.vcvt` is rejected with `requires sat attr for this vcvt type
pair`. A legacy-only graph cannot be described as direct/legacy equality.
The direct-only same-layout `si32` graphs likewise do not establish legacy,
layout allocator, or TD support. The measurements validate emitted IR, not
numeric results, NPU execution, or untested layouts and lengths. The
`pmode="zero"` observation does not establish semantics for other pmodes.

## Reproduce

Run from the authority worktree. The command writes no files; it asserts the
status matrix, absence of residual VMI/unrealized casts, full-output equality,
default/explicit-`R` and pmode-zero equality, and physical leaf attributes.
It uses the existing local binary;
check its hash first if that shared build has changed.

```bash
sha256sum ../../../../.work/build-recon/tools/pto-test-opt/pto-test-opt
PTO_TEST_OPT="$(realpath ../../../../.work/build-recon/tools/pto-test-opt/pto-test-opt)" python3 - <<'PY'
import collections
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

binary = os.environ["PTO_TEST_OPT"]
counts = (1, 2, 4, 8, 64, 128, 256)
layouts = {"c": "contiguous", "d2": "deinterleaved=2",
           "d4": "deinterleaved=4", "ls2": "contiguous, lane_stride=2",
           "ls4": "contiguous, lane_stride=4"}
pairs = (("c", "c"), ("c", "d2"), ("ls2", "c"), ("d2", "c"),
         ("c", "ls2"), ("c", "d4"), ("c", "ls4"), ("d2", "d2"),
         ("ls2", "ls2"), ("d4", "d4"))
types = (("f16", "i8", ("SAT", "NOSAT")),
         ("f16", "si32", ("",)), ("bf16", "si32", ("SAT", "NOSAT")))

def probe(job):
    src, dst, sat, layout, n, rnd, pmode = job
    a, b = layout
    x = f"!pto.vmi.vreg<{n}x{src}, #pto.vmi.layout<{layouts[a]}>>"
    y = f"!pto.vmi.vreg<{n}x{dst}, #pto.vmi.layout<{layouts[b]}>>"
    attrs = ", ".join(f'{k} = "{v}"' for k, v in
                      (("rounding", rnd), ("saturate", sat), ("pmode", pmode)) if v)
    attrs = " {" + attrs + "}" if attrs else ""
    ir = (f"module {{ func.func @probe(%x: {x}) -> {y} {{ "
          f"%z = pto.vmi.vcvt %x{attrs} : {x} -> {y} "
          f"return %z : {y} }} }}")
    if not rnd and not pmode:
        verify = subprocess.run((binary, "-", "-verify-each"), input=ir,
                                text=True, capture_output=True, timeout=30,
                                check=False)
        assert verify.returncode == 0, (job, verify.stderr)
    outputs = []
    for flags in (("-vmi-to-vpto",),
                  ("-vmi-lower-unified-to-legacy", "-vmi-to-vpto")):
        run = subprocess.run((binary, "-", *flags, "-verify-each"),
                             input=ir, text=True, capture_output=True,
                             timeout=30, check=False)
        complete = (run.returncode == 0 and "pto.vmi." not in run.stdout
                    and "unrealized_conversion_cast" not in run.stdout)
        outputs.append(run.stdout if complete else None)
    return job, outputs

base_jobs = [(src, dst, sat, layout, n, "", "")
             for src, dst, sats in types for sat in sats
             for layout in pairs for n in counts]
with ThreadPoolExecutor(max_workers=8) as pool:
    base = dict(pool.map(probe, base_jobs))
all_n = set(counts)
long_n = all_n - {1}
shared = {(("c", "d2"), n) for n in long_n} | {(("ls2", "c"), n) for n in all_n}
same = ({(("c", "c"), n) for n in (1, 2, 4, 8, 64)}
        | {(("d2", "d2"), n) for n in (1, 2, 4, 8, 64, 128)}
        | {(("ls2", "ls2"), n) for n in (1, 2, 4, 8)}
        | {(("d4", "d4"), n) for n in all_n})
expected = {("f16", "i8"): (0, 13, 0),
            ("f16", "si32"): (22, 0, 13),
            ("bf16", "si32"): (22, 0, 13)}
for src, dst, sats in types:
    for sat in sats:
        rows = [(k, v) for k, v in base.items() if k[:3] == (src, dst, sat)]
        direct_only = {(k[3], k[4]) for k, (d, l) in rows if d is not None and l is None}
        legacy_only = {(k[3], k[4]) for k, (d, l) in rows if d is None and l is not None}
        both = {(k[3], k[4]) for k, (d, l) in rows if d is not None and l is not None}
        assert (direct_only, legacy_only, both) == (
            (set(), {(p, n) for p in (("c", "ls2"), ("d2", "c"))
                     for n in (all_n if p == ("c", "ls2") else long_n)}, set())
            if dst == "i8" else (same, set(), shared))
        actual = (len(direct_only), len(legacy_only), len(both))
        assert actual == expected[src, dst], (src, dst, sat, actual)
        print(src, dst, sat or "absent", "D/L/DL", actual)

active = [k for k, v in base.items() if any(out is not None for out in v)]
variants = [(*k[:5], rnd, pmode) for k in active
            for rnd, pmode in [(r, "") for r in ("R", "A", "F", "C", "Z")]
            + [("", "zero")]]
with ThreadPoolExecutor(max_workers=8) as pool:
    trials = dict(pool.map(probe, variants))
for job, outputs in {**base, **trials}.items():
    src, dst, sat, layout, n, rnd, pmode = job
    original = base[(src, dst, sat, layout, n, "", "")]
    assert tuple(x is not None for x in outputs) == tuple(x is not None for x in original)
    if all(x is not None for x in outputs):
        assert outputs[0] == outputs[1], job
    for path, out in enumerate(outputs):
        if out is None:
            continue
        leaves = [line for line in out.splitlines() if "= pto.vcvt " in line]
        assert leaves, job
        ops = re.findall(r"= pto\.([a-z0-9_]+)", out)
        parts = [re.search(r'part = "([A-Z]+)"', line).group(1) for line in leaves]
        if dst == "i8" and layout == ("d2", "c"):
            arity, expected_parts = (2, 1), ["EVEN", "ODD"]
            expected_ops = ["pset_b16", "pset_b8", "vcvt", "vcvt", "vor"]
            assert '!pto.mask<b8>' in out.split('= pto.vor ')[1], job
        elif dst == "i8":
            width = 2 if n == 256 else 1
            arity, expected_parts = (width, width), ["EVEN"] * width
            expected_ops = ["pset_b16"] + ["vcvt"] * width
        elif layout == ("c", "d2"):
            arity = (2, 4) if n == 256 else (1, 2)
            expected_parts = ["EVEN", "EVEN", "ODD", "ODD"] if n == 256 else ["EVEN", "ODD"]
            expected_ops = ["pset_b16"] + ["vcvt"] * arity[1]
        else:
            width = (1 if layout in (("c", "c"), ("ls2", "ls2")) else
                     (1 if n <= 64 else 2 if n == 128 else 4)
                     if layout == ("ls2", "c") else
                     (1 if n == 1 else 2) if layout == ("d2", "d2") else
                     (1 if n == 1 else 2 if n == 2 else 4))
            arity, expected_parts = (width, width), ["EVEN"] * width
            expected_ops = ["pset_b16"] + ["vcvt"] * width
        signature = next(line for line in out.splitlines() if "func.func @probe" in line)
        lhs, rhs = signature.split(" -> ", 1)
        assert (lhs.count(f"!pto.vreg<128x{src}>"),
                rhs.count(f"!pto.vreg<{256 if dst == 'i8' else 64}x{dst}>")) == arity, job
        assert ops == expected_ops and parts == expected_parts, job
        for line in leaves:
            attrs = re.search(r"\{([^}]*)\}", line).group(1)
            expected_rnd = rnd or "R"
            assert f'rnd = "{expected_rnd}"' in attrs, job
            assert (f'sat = "{sat}"' in attrs) if sat else ('sat =' not in attrs)
            assert f"!pto.vreg<128x{src}>, !pto.mask<b16>" in line, job
            assert f"!pto.vreg<{256 if dst == 'i8' else 64}x{dst}>" in line, job
        if rnd == "R" or pmode == "zero":
            assert out == original[path], job
print("base=350 active=131 variants=786 both-path-byte-diffs=0")
PY
```

Source contracts: `lib/PTO/IR/VMI/VMICvt.cpp:344-630`,
`lib/PTO/IR/VMI/VMIHelpers.cpp:22-90`, and
`lib/PTO/IR/VPTO/vcvt/VPTOVcvtInternal.h:188-430`.
