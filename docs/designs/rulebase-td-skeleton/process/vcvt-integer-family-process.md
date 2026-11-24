<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
-->

# Integer-source `vcvt` conversion inventory

This is a process snapshot for the recon workspace on 2026-10-13. It separates
the direct `pto.vcvt` hardware contract from the narrower unified VMI and
legacy lowering contracts. The source tree is
`PTOAS-5/.work/upstream-port/workspaces/port-upgrade-recon`; the executable is
`PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt`. The root `build/`
binary is older and was excluded from the results below.

## Contract and counts

Direct VPTO has 23 integer-source pairs: 17 integer-to-integer and 6
integer-to-float. Each row below passed direct verifier parsing with one full
2048-bit physical source and result register. The source mask port is `b8` for
8-bit input, `b16` for 16-bit input, and `b32` for 32/64-bit input. For 2:1 or
1:2 width ratios `part` is `EVEN` or `ODD`; for 4:1 or 1:4 it is `P0` through
`P3`. Each direct probe used the first part (`EVEN` or `P0`); this is a contract
probe, not a proof of every part's data semantics. `rnd` is absent except for
the three indicated integer-to-float rows. `sat` is required on every integer
narrowing row and absent elsewhere.

| Pair | Direct attributes | Unified VMI / legacy status |
| --- | --- | --- |
| `ui8 -> ui16`, `si8 -> si16` | `part` | Both lower at N=64 `LS2 -> C`, N=256 `C -> D2` |
| `ui8 -> ui32`, `si8 -> si32` | `part` (`P0..P3`) | Both lower at N=64 `LS4 -> C`, N=256 `C -> D4` |
| `ui16 -> ui32`, `si16 -> si32` | `part` | Both lower at N=64 `LS2 -> C`, N=256 `C -> D2` |
| `si16 -> ui32` | `part` | Unified VMI parses; legacy `extsi` rejects unsigned result |
| `si32 -> si64` | `part` | VMI vreg rejects 64-bit logical element |
| `ui16 -> ui8`, `si16 -> ui8` | `sat`, `part` | Both lower at N=64 `C -> LS2`, N=256 `D2 -> C` |
| `ui32 -> ui16`, `ui32 -> si16`, `si32 -> ui16`, `si32 -> si16` | `sat`, `part` | All lower at N=64 `C -> LS2`, N=256 `D2 -> C` |
| `ui32 -> ui8`, `si32 -> ui8` | `sat`, `part` (`P0..P3`) | Both lower at N=64 `C -> LS4`, N=256 `D4 -> C` |
| `si64 -> si32` | `sat`, `part` | VMI vreg rejects 64-bit logical element |
| `ui8 -> f16` | `part` | Unified VMI verifier requires explicitly signed integer source |
| `si8 -> f16` | `part` | Legacy accepts; N=64/128/256 `C -> D2` and N=256 `D2 -> D4` lower; N=64/128/256 `LS2 -> C` fail conversion |
| `si16 -> f16` | `rnd="R"`; no `part` | Unified VMI parses; legacy `sitofp` rejects pair |
| `si16 -> f32` | `part`; no `rnd` | Unified VMI parses; legacy `sitofp` rejects pair |
| `si32 -> f32` | `rnd="R"`; no `part` | Lowers at N=64 `C -> C`; already in PDLL trial table for N=1,2,4,8,64,128,256 |
| `si64 -> f32` | `rnd="R"`, `part` | VMI vreg rejects 64-bit logical element |

`C` means `#pto.vmi.layout<contiguous>`, `D2/D4` mean
`#pto.vmi.layout<deinterleaved = 2/4>`, and `LS2/LS4` mean
`#pto.vmi.layout<contiguous, lane_stride = 2/4>`. `SAT` was used for every
narrowing legacy probe. The direct VPTO row's `sat` also accepts `NOSAT` by
contract; the probes did not test all value-level saturation behavior.

The pair counts are: 23 direct; 19 representable by VMI vreg and unified
`vcvt` (three 64-bit pairs and `ui8 -> f16` are rejected); 16 dispatch to a
verifier-accepted legacy op (the other three fail: `si16 -> ui32`,
`si16 -> f16`, `si16 -> f32`). Sixteen does not mean every layout lowers:
`si8 -> f16` `LS2 -> C` currently fails despite the registered cast relation.
The N=128 `si32 -> ui8` `D2 -> LS2` probe passed with the recon executable.
The actual run produced 23/23 direct verifier successes, 14/14 integer pairs
at N=64 and again at N=256 through legacy lowering, and 3/3 `si8 -> f16`
`C -> D2` successes at N=64/128/256. The three `si8 -> f16` `LS2 -> C`
probes failed with `failed to apply conversion patterns`; `si16 -> ui32`
failed in legacy `extsi`; `si16 -> f16/f32` failed in legacy `sitofp`.

## Physical graph groups

The existing PDLL trial table has no integer-to-integer row and only the
`si32 -> f32` integer-to-float rows. The C++ legacy lowering has many integer
graphs, but adding a TableGen signature does not automatically make their
PDLL graphs available. Existing PDLL rewrite bodies are fixed to mask width
and attributes; reuse below means the physical graph and ports are identical.

| Candidate signatures and tested N/layout | Physical data flow | PDLL reuse |
| --- | --- | --- |
| `si16 -> ui32`, `si16 -> si32`, `ui16 -> ui32`, `si16 -> f32`; N=64 `LS2 -> C`, N=256 `C -> D2` | `b16` mask, `vcvt` `EVEN` alone for compact lane stride or `EVEN/ODD` and pack for dense | `WidenB16Single`, `WidenB16One/Two` as dictated by physical part count; same no-rnd/no-sat ports |
| `ui8 -> ui16`, `si8 -> si16`, `si8 -> f16`; N=64 `LS2 -> C`, N=256 `C -> D2` | Same 2x widening topology with `b8` mask | Needs a `b8` form or mask-parametric graph; `WidenB16*` currently hardcodes `b16`; `si8 -> f16` `LS2 -> C` still fails in legacy lowering |
| `ui8 -> f16` direct VPTO only | Same `b8`/2x physical topology | Requires explicit unsigned int-to-float VMI semantics before any VMI graph row is usable |
| `ui8 -> ui32`, `si8 -> si32`; N=64 `LS4 -> C`, N=256 `C -> D4` | `b8` mask, four packed parts or selected compact part | `WidenFP8Four` and `WidenFP8DenseOne/Two/Four` have matching no-rnd/no-sat ports; choose by exact source/result physical arity |
| `si32 -> f32`; N=64 `C -> C` | Pointwise one register, `b32` mask, `rnd="R"` | Existing `SameWidthSIToFPOne/Two/Four`; seven N rows already present |
| `si16 -> f16`; N=64 `C -> C` candidate | Pointwise, `b16` mask, `rnd="R"` | New `b16` graph variant; existing same-width graph hardcodes `b32` |
| Integer 32->16, 16->8, 32->8 narrowing; N=64 `C -> LS2/LS4`, N=256 `D2/D4 -> C` | `sat`, selected `part`; dense multi-source forms merge with `vor`; no `rnd` | New integer narrowing rewrites or parameterized variants; current `Narrow*` emits `rnd="R"` |
| `si32 -> si64`, `si64 -> si32/f32` | Physical 32/64-bit widening or narrowing; VMI currently cannot type 64-bit vreg | New VMI type support, cast layouts, and graphs; `si64 -> f32` additionally needs `rnd` and `part` |

For the first group, graph reuse does not remove the `si16 -> ui32` legacy
signedness block or the `si16 -> f32` legacy `sitofp` block. `si8 -> f16`
`C -> D2` already lowers through the C++ rule emitter; its `LS2 -> C` rule
currently selects an EvenOdd plan despite a one-to-one physical part relation,
which accounts for the conversion failure.

## Reproduction

From `PTOAS-5`, the direct probe below is representative of all 23 rows. Set
the physical lane counts to `2048 / sourceBits` and `2048 / resultBits`, and
use the attributes and mask granularity in the table.

```bash
printf '%s\n' 'module { func.func @probe(%s: !pto.vreg<128xsi16>, %m: !pto.mask<b16>) -> !pto.vreg<64xf32> { %r = pto.vcvt %s, %m {part = "EVEN"} : !pto.vreg<128xsi16>, !pto.mask<b16> -> !pto.vreg<64xf32> return %r : !pto.vreg<64xf32> } }' |
  .work/build-recon/tools/pto-test-opt/pto-test-opt - -o /dev/null
```

The VMI probe below succeeds through legacy lowering. Change the source and
result types to `64xsi16` and `64xf32`, retaining the layouts, to reproduce
the current legacy `sitofp` rejection.

```bash
printf '%s\n' 'module { func.func @probe(%s: !pto.vmi.vreg<64xsi16, #pto.vmi.layout<contiguous, lane_stride = 2>>) -> !pto.vmi.vreg<64xsi32, #pto.vmi.layout<contiguous>> { %r = pto.vmi.vcvt %s : !pto.vmi.vreg<64xsi16, #pto.vmi.layout<contiguous, lane_stride = 2>> -> !pto.vmi.vreg<64xsi32, #pto.vmi.layout<contiguous>> return %r : !pto.vmi.vreg<64xsi32, #pto.vmi.layout<contiguous>> } }' |
  .work/build-recon/tools/pto-test-opt/pto-test-opt - \
    -vmi-lower-unified-to-legacy -vmi-to-vpto -o /dev/null
```

The existing `test/lit/vmi_new/vmi_to_vpto_integer_casts.pto` and
`test/lit/vmi_new/vmi_vcvt_s8_to_f16_lower.pto` cover representative legacy
paths. The PDLL trial is invoked with `-vmi-to-vpto=vmi-parts-trial=true`;
its current signature list is `lib/PTO/Transforms/VMIToVPTO/VMICvtTrialPatterns.td`.
The direct legality contract is
`lib/PTO/IR/VPTO/vcvt/VPTOVcvtInternal.h`, applied by
`lib/PTO/IR/VPTO/vcvt/VPTOVcvt.cpp::VcvtOp::verify`. The separate
intrinsic-name/operand table is
`lib/PTO/Transforms/VPTO/VPTOCANN900LLVMEmitterTypeHelpers.cpp`.
