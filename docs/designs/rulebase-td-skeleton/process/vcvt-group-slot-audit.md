<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Unified `vcvt` Group-Slot Layout Audit

## Authority and scope

Measured on 2026-10-13 with the authority source tree
`.work/upstream-port/workspaces/port-upgrade-recon` and its designated
`.work/build-recon/tools/pto-test-opt/pto-test-opt` binary. The worktree had
in-progress TD/PDLL/generator edits; this audit did not rebuild the binary or
test those edits. The probes establish MLIR verifier, layout-validation pass,
and VPTO lowering behavior of that binary. They do not establish runtime
numerical behavior or CA-model/NPU execution.

The matrix contains 224 **pre-assigned** `pto.vmi.vcvt` cells from 20 concrete
type pairs. It uses `N = num_groups = G` for `G={1,2,4,8}`, `slots={1,8}`,
and the following source/result layout forms:

| Form | Source -> result | Cells |
| --- | --- | ---: |
| S1 | `gs(G,slots=1)` -> same | 80 |
| S8 | `gs(G,slots=8)` -> same, both lane stride 1 | 80 |
| Natural | `gs(G,slots=8,stride=2/4)` -> `gs(G,slots=8)` for widening; inverse for narrowing | 64 |

The 20 type pairs are `bf16->f32`, `f32->bf16`, `f16->f32`,
`f32->f16`, `bf16->f16`, `f16->bf16`, `si8->f16`, `si32->f32`,
`ui8->ui16`, `si8->si16/si32`, `ui8->ui32`, `si16->si32`,
`si32->si16/si8`, `ui32->ui8`, `f16->si8/f8E4M3FN/ui8`, and
`f32->si32`. Narrowing used `saturate="SAT"` except `si32->si8`,
which used `NOSAT`; `bf16->f16` also used the required `SAT`.
Other attributes were omitted. This is a selected type/attribute matrix, not
an exhaustive `vcvt` contract.

## Reproduction and stage counts

The local probe and per-cell output are `/tmp/vcvt_gs_matrix.py` and
`/tmp/vcvt_gs_matrix.jsonl`. The exact tested module and pass sequences
can be regenerated without the temporary script:

```bash
python3 - <<'PY' > /tmp/vcvt_gs_matrix.jsonl
import concurrent.futures
import json
import subprocess

binary = ("/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/"
          ".work/build-recon/tools/pto-test-opt/pto-test-opt")
pairs = [
    ("bf16", "f32", "", 2), ("f32", "bf16", 'saturate = "SAT"', -2),
    ("f16", "f32", "", 2), ("f32", "f16", 'saturate = "SAT"', -2),
    ("bf16", "f16", 'saturate = "SAT"', 1), ("f16", "bf16", "", 1),
    ("si8", "f16", "", 2), ("si32", "f32", "", 1),
    ("ui8", "ui16", "", 2), ("si8", "si16", "", 2),
    ("si8", "si32", "", 4), ("ui8", "ui32", "", 4),
    ("si16", "si32", "", 2), ("si32", "si16", 'saturate = "SAT"', -2),
    ("si32", "si8", 'saturate = "NOSAT"', -4),
    ("ui32", "ui8", 'saturate = "SAT"', -4),
    ("f16", "si8", 'saturate = "SAT"', -2),
    ("f16", "f8E4M3FN", 'saturate = "SAT"', -2),
    ("f16", "ui8", 'saturate = "SAT"', -2),
    ("f32", "si32", 'saturate = "SAT"', 1),
]
passes = [
    (), ("-vmi-lower-unified-to-legacy", "-pto-validate-vmi-layout-ir"),
    ("-vmi-to-vpto",), ("-vmi-lower-unified-to-legacy", "-vmi-to-vpto"),
]

def probe(case):
    src, dst, attrs, g, slots, src_stride, dst_stride = case
    def typ(elem, stride):
        suffix = f", lane_stride = {stride}" if stride != 1 else ""
        layout = f"#pto.vmi.layout<num_groups = {g}, slots = {slots}{suffix}>"
        return f"!pto.vmi.vreg<{g}x{elem}, {layout}>"
    source, result = typ(src, src_stride), typ(dst, dst_stride)
    attr_text = " {" + attrs + "}" if attrs else ""
    ir = (f"module {{ func.func @probe(%x: {source}) -> {result} {{ "
          f"%y = pto.vmi.vcvt %x{attr_text} : {source} -> {result} "
          f"return %y : {result} }} }}")
    stages = []
    for flags in passes:
        run = subprocess.run((binary, "-", *flags), input=ir, text=True,
                             capture_output=True, timeout=15)
        errors = [line.strip() for line in run.stderr.splitlines()
                  if "error:" in line]
        stages.append({"pass": run.returncode == 0,
                       "first_error": errors[0] if errors else "",
                       "vcvt_count": run.stdout.count("= pto.vcvt ")
                                     if run.returncode == 0 else None})
    return {"src": src, "dst": dst, "N": g, "G": g, "slots": slots,
            "src_stride": src_stride, "dst_stride": dst_stride,
            "stages": stages}

cases = []
for src, dst, attrs, ratio in pairs:
    for g in (1, 2, 4, 8):
        for slots in (1, 8):
            strides = [(1, 1)]
            if slots == 8 and ratio in (2, 4):
                strides.append((ratio, 1))
            elif slots == 8 and ratio in (-2, -4):
                strides.append((1, -ratio))
            cases.extend((src, dst, attrs, g, slots, ss, ds)
                         for ss, ds in strides)
with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
    for record in pool.map(probe, cases):
        print(json.dumps(record))
PY
```

The script generates each module in memory and invokes
`pto-test-opt -` with four independent pass sequences:

1. no pass: parse and unified-op verifier;
2. `-vmi-lower-unified-to-legacy -pto-validate-vmi-layout-ir`;
3. `-vmi-to-vpto`: direct unified-op lowering;
4. `-vmi-lower-unified-to-legacy -vmi-to-vpto`: legacy lowering.

The JSONL records the type pair, N/G, slots, strides, and each stage's success,
first diagnostic, and physical `pto.vcvt` count where applicable.
The original local script additionally counted function-input registers.
All successful VPTO outputs had no residual `pto.vmi.` operation.

| Stage | Pass | Fail |
| --- | ---: | ---: |
| Unified verifier | 224 | 0 |
| Legacy plus layout-validation pass | 194 | 30 |
| Direct VPTO | 172 | 52 |
| Legacy VPTO | 146 | 78 |

Across the same 224 cells, the four-stage status strings
(`Y=pass`, `N=fail`, in the order above) are:
`YYYY=146`, `YYNN=32`, `YNNN=20`, `YYYN=16`, `YNYN=10`.
Thus pass 2 alone is not an executable-layout oracle: for example,
`si8->f16` passes it but both VPTO paths fail. Direct VPTO also accepts
some cells that the legacy layout check rejects.

One standalone successful probe, with `G=N=8` and eight physical parts:

```bash
/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt - -vmi-to-vpto <<'IR'
module {
  func.func @probe(%x: !pto.vmi.vreg<8xf32, #pto.vmi.layout<num_groups = 8, slots = 1>>) -> !pto.vmi.vreg<8xf16, #pto.vmi.layout<num_groups = 8, slots = 1>> {
    %y = pto.vmi.vcvt %x {saturate = "SAT"} : !pto.vmi.vreg<8xf32, #pto.vmi.layout<num_groups = 8, slots = 1>> -> !pto.vmi.vreg<8xf16, #pto.vmi.layout<num_groups = 8, slots = 1>>
    return %y : !pto.vmi.vreg<8xf16, #pto.vmi.layout<num_groups = 8, slots = 1>>
  }
}
IR
```

It emits eight `pto.vcvt{part="EVEN",sat="SAT"}` instructions with eight
physical source and eight physical result registers. Replacing each
`slots = 1` with `slots = 8`, and setting the result `lane_stride = 2`,
emits one physical `pto.vcvt` with one source and one result register.

## Hard shape boundary

`VMIVRegType::verify` requires a `group_slots` value to have exactly
`N == num_groups` logical lanes
(`lib/PTO/IR/VMI/VMIHelpers.cpp:444-450`). Explicit probes with
`(N,G)=(1,2),(64,1),(64,8),(128,4),(256,8)` all failed while parsing the
type, with `expected num_groups layout to describe exactly one logical
result lane per group`. Hence **all** requested `N={64,128,256}` combined
with `G={1,2,4,8}` are rejected before any cast layout or emission decision.
The same applies to any `N!=G` pair, including a short vector with a
different group count.

Physical arity then depends on `slots`, not on the bit-width expansion
factor: for these valid `N=G` cells, `slots=1` has `G` input and `G`
result physical registers, while `slots=8` has one of each. The latter is
a single-carrier packet, even when the conversion changes element width.

## Lowerable forms and physical graphs

The following descriptions mean **both** direct and legacy VPTO paths pass
for every `G=1,2,4,8`, unless a narrower G set is shown. They describe
pre-assigned layouts, not allocator-selected layouts.

| Form | Concrete pairs that lower | Physical graph |
| --- | --- | --- |
| S1 | `f16<->f32`, `f32->bf16`, `si32->f32`, `ui8->ui16/ui32`, `si8->si16/si32`, `si16->si32`, `si32->si16`, `ui32->ui8`, `f16->si8/ui8`, `f32->si32` | `G` source and `G` result registers; usually one `vcvt` per group |
| S1 | `bf16->f32` | `G` source and result registers; `G=1` emits one `vcvt`, `G=2/4/8` use non-`vcvt` interleave/bitcast conversion |
| S8 | `bf16<->f32` for `G=2/4/8`; `si32->f32`, `f32->si32`; integer widening `ui8->ui16/ui32`, `si8->si16/si32`, `si16->si32` for `G=1/2/4/8` | One source/result register; `bf16->f32` uses zero + `vintlv` + `vbitcast`; several integer widening pairs use `vzunpack`/`vsunpack`, so `vcvt` count can be zero |
| Natural 2x | `f16/bf16->f32`, `f32->f16/bf16`, `ui8->ui16`, `si8->si16`, `si16->si32`, `si32->si16`, `ui32->ui8`, `f16->si8/ui8` | One source/result register and one `vcvt`; widening uses source stride 2, narrowing result stride 2 |
| Natural 4x | `si8->si32`, `ui8->ui32`, `ui32->ui8` | One source/result register and one `vcvt`; widening uses source stride 4, narrowing result stride 4 |

`f32->bf16` S1 and S8 differ in arity and instruction count. For
`G=8`, S1 emits eight `vcvt` leaves; S8 emits one. Conversely,
`bf16->f32` S8 does **not** emit a `vcvt`: the observed one-carrier graph
constructs zero, interleaves it with the source, then bitcasts the low half.
These distinctions are physical graph facts; treating every accepted
`vcvt` root as one physical `pto.vcvt` would be inaccurate.

## Failure boundaries

| Pre-assigned cell | Observation |
| --- | --- |
| `f16->f32` and `f32->f16`, S8, all four G | `YNYN`: direct emits one `vcvt`, but the legacy `extf/truncf` layout relation is absent and legacy VPTO rejects it. |
| `bf16<->f32`, S8, `G=1` | `YNYN`: same direct-only boundary; generated BF16/F32 S8 legal rows list only `N=2/4/8`. |
| `si32->si16`, `ui32->ui8`, `f16->si8/ui8`, S8, all G | `YYYN`: direct emits a one-carrier `vcvt`; the legacy VPTO shape guard rejects the matching S8 relation even though the separate layout-validation pass exits 0. |
| `bf16<->f16`, S1/S8, all G | `YNNN`: unified verifier admits the same-width FP pair, but no tested group-slot lowering. |
| `si8->f16`, S1/S8/Natural; `si32->si8`, S1/S8/Natural; `f16->f8E4M3FN`, S1/Natural | Both VPTO paths fail. Many pass the standalone layout-validation pass; `f16->f8E4M3FN` S8 fails it too. These are not executable group-slot cells in this matrix. |

The corresponding first errors are retained per cell in the JSONL.
`-vmi-to-vpto` can report `VMI-RESIDUAL-OP` /
`failed to apply conversion patterns`; the legacy path reports
`VMI-UNSUPPORTED` and the missing cast relation where its residual-op guard
has a narrower shape contract. For instance, `f16->f32` S8 fails the
`extf` cast relation check, while `si8->f16` passes the layout-validation
pass yet leaves an unsupported `sitofp` group-slot shape. These are distinct
failure layers, not a single verifier rejection.

## Allocator boundary

The generated solver cast-legality table in the designated build
(`.work/build-recon/lib/PTO/Transforms/vmi-rule-tables/VMIRuleSolver.gen.inc:17-59`)
contains `gs(1)->gs(1)`, natural `gs(8,stride=2/4)->gs(8)` and
inverse rows, integer `gs(2/4/8)->gs(2/4/8)` widening rows, and the
`bf16<->f32` S8 rows limited to `N=2/4/8`. Those rows describe legal
relations for legacy cast queries. A separate `truncf` exception explicitly
says that its matching group-slot reduction pair is **validation only** and
adds no layout-assignment candidate
(`lib/PTO/Transforms/VMI/VMILayoutSupportQueryHelpers.inc:274-299`).

Most importantly, the probe starts with layouts already attached to both
VMI values. It never runs `-vmi-layout-assignment`, never asks the allocator
to enumerate candidates for a unified `vcvt`, and does not prove that a legal
legacy row will be selected in a normal program. The neighboring
`vcvt-scalar-contract-matrix-probe.md` records that unified `VMICvtOp` is
skipped by the pre-lowering layout planner; its ordinary cast candidates
belong to legacy cast ops. Direct-only successes above cannot be advertised
as allocator coverage or as proposed PDLL row coverage.
