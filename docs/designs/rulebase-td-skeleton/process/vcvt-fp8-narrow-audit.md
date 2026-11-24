<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Unified `vcvt` FP8/HiF8 Narrowing Audit

## Authority and Scope

This audit was run on 2026-10-13 in
`.work/upstream-port/workspaces/port-upgrade-recon` at `28490b4ba`, using
`/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt`.
The worktree also had unrelated in-progress TD/PDLL/generator edits; this audit
did not rebuild the binary or test those edits. All results below are MLIR
parse, verifier, pass, and physical VPTO verifier results. They do not establish
A5 instruction execution, numerical results, or NPU/CA-model behavior.

The logical signatures are
`!pto.vmi.vreg<NxSRC> -> !pto.vmi.vreg<NxDST>`, with
`N = 1, 2, 4, 8, 64, 128, 256`, `SRC = f32, f16, bf16`, and
`DST = f8E4M3FN, f8E5M2, !pto.hif8`. Unless a layout is shown, the input
has no assigned layout. Every baseline case supplied `saturate = "SAT"` and
omitted `rounding`.

## Reproduction

From the authority worktree, the baseline command for each generated input is:

```sh
/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt INPUT.pto \
  -vmi-lower-unified-to-legacy \
  -vmi-mask-granularity-assignment \
  -vmi-layout-assignment \
  -vmi-to-vpto
```

The following command generates all 63 baseline inputs in memory and prints
the first failed stage. It leaves the worktree unchanged.

```sh
python3 - <<'PY'
import itertools
import subprocess

binary = ('/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/'
          '.work/build-recon/tools/pto-test-opt/pto-test-opt')
stages = (
    ('verify', ()),
    ('legacy', ('-vmi-lower-unified-to-legacy',)),
    ('assign', ('-vmi-lower-unified-to-legacy',
                '-vmi-mask-granularity-assignment', '-vmi-layout-assignment')),
    ('vpto', ('-vmi-lower-unified-to-legacy',
              '-vmi-mask-granularity-assignment', '-vmi-layout-assignment',
              '-vmi-to-vpto')),
)
for src, dst, n in itertools.product(
    ('f32', 'f16', 'bf16'), ('f8E4M3FN', 'f8E5M2', '!pto.hif8'),
    (1, 2, 4, 8, 64, 128, 256)):
    source = f'!pto.vmi.vreg<{n}x{src}>'
    result = f'!pto.vmi.vreg<{n}x{dst}>'
    ir = (f'module {{ func.func @probe(%s: {source}) -> {result} {{ '
          f'%d = pto.vmi.vcvt %s {{saturate = "SAT"}} : '
          f'{source} -> {result} return %d : {result} }} }}')
    for stage, passes in stages:
        run = subprocess.run((binary, *passes), input=ir, text=True,
                             capture_output=True)
        if run.returncode:
            errors = [line.strip() for line in run.stderr.splitlines()
                      if 'error:' in line]
            print(src, dst, n, stage, ' | '.join(errors))
            break
    else:
        print(src, dst, n, 'ok')
PY
```

The baseline produced 56 `ok` cells. All seven `bf16 -> !pto.hif8` cells
passed the unified verifier, legacy conversion, and layout assignment, then
failed at physical `pto.vcvt` verification with
`unsupported vcvt source/result element type pair`.

## Contract Intersection

Here `rounding` is optional at the unified operation, while `saturate` is
required and must be exactly `SAT` or `NOSAT`. The old narrowing lowering
supplies the physical `rnd` default `R` for FP8 and `A` for HiF8. The table
shows only modes accepted by both the unified verifier and physical VPTO
verifier; the mode check used `N=64`, `saturate="NOSAT"`, and the old pipeline.

| Logical source -> result | Executable explicit rounding | Omitted rounding | Physical `part` family |
| --- | --- | --- | --- |
| `f32 -> f8E4M3FN/f8E5M2` | `R/A/H/Z` | `R` | `P0..P3` |
| `f16/bf16 -> f8E4M3FN/f8E5M2` | `R/A/Z` | `R` | `EVEN/ODD` |
| `f32/f16 -> !pto.hif8` | `A/H` | `A` | `P0..P3` / `EVEN/ODD` |
| `bf16 -> !pto.hif8` | none | fails | no physical pair |

The unified verifier accepts `R/A/H/Z` for all these narrowing pairs and
rejects `F/C`. Physical `f16/bf16 -> FP8` permits `R/A/F/Z/C`, so `H` reaches
the physical verifier and fails with `rnd attr is not valid for this vcvt type
pair`; `F/C` fail earlier at `pto.vmi.vcvt`. Physical HiF8 permits only
`A/H`, so unified `R/Z` reach the physical verifier and fail there. The
physical contract contains no `bf16 -> HiF8` row, regardless of rounding.
Omitting `saturate`, or spelling it outside `SAT/NOSAT`, fails at the unified
verifier. Both legal saturation values were observed to reach physical VPTO.

Source anchors in this worktree:

- `lib/PTO/IR/VMI/VMICvt.cpp:393` (unified rounding), `:479` (saturation),
  `:539` (logical lane equality and verifier entry).
- `lib/PTO/IR/VPTO/vcvt/VPTOVcvtInternal.h:188` (f32 rows), `:206`
  (f16 rows), `:228` (bf16 rows); `lib/PTO/IR/VPTO/vcvt/VPTOVcvt.cpp:65`
  (physical verifier).
- `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOConversionInternals.cpp:380`
  (default `R/A`); `lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:319`
  (unified to legacy direction dispatch).

## Observed Fixed Graphs

`c` means `#pto.vmi.layout<contiguous>`, `lsK` means contiguous with
`lane_stride = K`, and `dK` means `deinterleaved = K`. These are physical
`pto.vcvt` counts after the old pipeline, not proposed PDLL coverage. For
default layout assignment, all 56 successful type/length cells were checked:
the 21 f32 cells assigned `c -> ls4`, and the 35 f16/bf16 cells assigned
`c -> ls2`.

| Source width and assigned layout | N | Physical graph per logical conversion |
| --- | --- | --- |
| `f32 -> 8`, `c -> ls4` | `1/2/4/8/64` | 1 `vcvt{P0}`, 0 `vor` |
| same | `128` | 2 `vcvt{P0}`, 0 `vor` |
| same | `256` | 4 `vcvt{P0}`, 0 `vor` |
| `f16/bf16 -> 8`, `c -> ls2` | `1/2/4/8/64/128` | 1 `vcvt{EVEN}`, 0 `vor` |
| same | `256` | 2 `vcvt{EVEN}`, 0 `vor` |

Each f32 leaf is `!pto.vreg<64xf32>, !pto.mask<b32> ->
!pto.vreg<256xDST>`; each 16-bit leaf is
`!pto.vreg<128xf16/bf16>, !pto.mask<b16> -> !pto.vreg<256xDST>`.
The logical `N=1` case still emits a full-width physical leaf with
`pset_b32 "PAT_ALL"`; this audit checks its IR validity, not its runtime
inactive-lane semantics.

Explicit-layout probes used `DST=f8E4M3FN`, `saturate="SAT"`, no rounding,
and only `SRC=f32/f16`. Their observed groups are:

| Signature | Successful N | Graph | Failed N and first diagnostic |
| --- | --- | --- | --- |
| `f32 d4 -> c` | `4/8/64/128/256` | 4 `vcvt{P0,P1,P2,P3}` + 3 `vor` | `1/2`: `VMI-RESIDUAL-OP` |
| `f32 d2 -> ls2` | `2/4/8/64/128` | 2 `vcvt{P0,P2}` + 1 `vor` | `1`: `VMI-RESIDUAL-OP` |
| same | `256` | 4 `vcvt` + 2 `vor` | none |
| `f16 d2 -> c` | `2/4/8/64/128/256` | 2 `vcvt{EVEN,ODD}` + 1 `vor` | `1`: `VMI-RESIDUAL-OP` |
| `f32 c -> c` | `256` | 4 `vdintlv` + 4 `vcvt` + 3 `vor` | `1/2/4/8/64/128`: no legal `truncf` layout relation |
| `f16 c -> c` | `128/256` | 1 `vdintlv` + 2 `vcvt` + 1 `vor` | `1/2/4/8/64`: no legal `truncf` layout relation |

The layout table and physical emitter are under
`lib/PTO/Transforms/VMI/VMILayoutSupportCastTables.inc` and
`lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp`. The `c -> c` rows include
rearrangement and therefore are separate fixed graphs from the stride and
deinterleaved rows.

## Direct Pass Boundary and Remaining Work

The current `-vmi-to-vpto` pass registers a pattern for unified `VMICvtOp`
(`lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp:825`), but its
cast classifier recognizes only `f32/f16/bf16` as floating-point types
(`lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp:7580`). An 8-bit floating
result therefore fails `getVMIRuleOpClass` before a rule binds. The spot
probes `f32 -> f8E4M3FN`, `f16 -> f8E4M3FN`, and `bf16 -> HiF8` at `N=64`
with explicit `c -> ls4/ls2` each produced `VMI-RESIDUAL-OP` under
`-vmi-to-vpto` alone. Unassigned types instead first trigger
`VMI-PASS-INVARIANT: vmi-to-vpto requires layout-assigned VMI types`.

The explicit-layout direct failure is reproducible without creating a file:

```sh
/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt -vmi-to-vpto <<'IR'
module {
  func.func @probe(%s: !pto.vmi.vreg<64xf32, #pto.vmi.layout<contiguous>>)
      -> !pto.vmi.vreg<64xf8E4M3FN, #pto.vmi.layout<contiguous, lane_stride = 4>> {
    %d = pto.vmi.vcvt %s {saturate = "SAT"}
        : !pto.vmi.vreg<64xf32, #pto.vmi.layout<contiguous>>
        -> !pto.vmi.vreg<64xf8E4M3FN, #pto.vmi.layout<contiguous, lane_stride = 4>>
    return %d : !pto.vmi.vreg<64xf8E4M3FN, #pto.vmi.layout<contiguous, lane_stride = 4>>
  }
}
IR
```

It exits 1 with `VMI-RESIDUAL-OP: failed to convert all VMI ops/types to VPTO`.

Consequently, the 56 successes above validate the **old**
`-vmi-lower-unified-to-legacy` path, not direct unified lowering or the
in-progress TD/PDLL trial. Before claiming direct fixed-graph coverage,
validate its exact type/layout/attribute cells and compare emitted physical
IR with the old-path oracle. This audit has not tested explicit-layout
graphs for `bf16`, `f8E5M2`, or HiF8; all legal rounding/saturation modes at
every N/layout; `pmode`; full CLI compilation; LLVM emission; simulator or
NPU execution; or numerical equivalence. The narrow explicit-layout probes
above are evidence for those specific signatures only.

## N64 PDLL graph syntax trial

`/tmp/ptoas-fp8-n64-trial.pdll` includes the real `PTOOps.td` and defines
three concrete N64 patterns: `f32→f8E4M3FN c→ls4` with default `R`,
`f16→HiF8 c→ls2` with default `A`, and
`bf16→f8E5M2 c→ls2` with explicit rounding limited to `R/A/Z`.
All three bind `SAT/NOSAT` from the root; the tested inputs use `SAT`,
`NOSAT`, and `SAT` respectively, with explicit `Z` in the third case.
Each graph creates
`op<pto.pset_b32/b16>` in PDLL and connects its SSA value to one physical
`op<pto.vcvt>`, followed by `pto.vmi.pack`; no C++ callback builds a
physical op. The exact independent compilation commands are:

```bash
PDLL=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/mlir-pdll
ROOT=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/upstream-port/workspaces/port-upgrade-recon
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
LLVM=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project
for format in mlir cpp; do
  "$PDLL" /tmp/ptoas-fp8-n64-trial.pdll \
    -I "$ROOT/include" -I "$BUILD/include" \
    -I "$LLVM/mlir/include" -I "$LLVM/llvm/include" \
    -I "$LLVM/build-shared/include" \
    -I "$LLVM/build-shared/tools/mlir/include" \
    -x="$format" -o "/tmp/ptoas-fp8-n64-trial.$format"
done
```

Both `mlir-pdll` forms and `mlir-opt` on the PDL output exited 0. The PDL
IR contains one `pto.pset_b*` operation per pattern and a `pto.vcvt`
operand bound to that mask value. The same three source cases pass the old
`-vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment
-vmi-layout-assignment -vmi-to-vpto -verify-each` pipeline, producing one
`vcvt` each with the stated `part/rnd/sat` values. Direct `-vmi-to-vpto`
still exits 1 with `VMI-RESIDUAL-OP`. The scratch PDLL was not registered
in PTOAS, so it establishes syntax and graph construction, not working
trial lowering. Its `/tmp` artifacts are disposable; the audited contract
and default-layout matrix above remain the source for integration.
