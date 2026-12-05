<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# vdiv division precision compatibility contract

## Scope

This note fixes the compatibility mapping for the `pto.vdiv` / `pto.vmi.vdiv`
division selector.  It covers the IR enum, the VMI and VPTO verifiers, the
PTODSL/CAPI/Python surface, and the VMIPAT native and software candidate
constraints. Software VMI division expands into physical graphs whose costs
are derived from emitted instructions. Product integration requires rebuilt
verifier, solver, and lowering tests; scratch graph checks alone do not prove it.

## Frozen legacy values

`Default` and `HighPrecision` keep both their numeric values and their textual
spellings for existing physical and tile consumers. This preserves the enum ABI;
it does not preserve every VMI input. The new VMI API rejects legacy
`high_precision`, as specified below, so VMI callers using that spelling must
choose an explicitly supported selector with the intended numerical contract.

| C++ case | Text | Value | Existing behavior |
| --- | --- | --- | --- |
| `DivPrecision::Default` | `default` | 0 | native divide |
| `DivPrecision::HighPrecision` | `high_precision` | 1 | legacy compensated SoftLib path |

`HighPrecision` is **not** renumbered to `DiffCompensation`.  Its value and
implementation remain the old compensated path for direct and tile consumers.
Aliasing it to a mainline selector would silently change the algorithm.

## Mainline selectors

Mainline selector names are available with fresh values so the frozen legacy
values stay untouched:

| Mainline name | C++ case | Text | Value |
| --- | --- | --- | --- |
| intrinsic | `DivPrecision::Intrinsic` | `intrinsic` | 2 |
| diff compensation | `DivPrecision::DiffCompensation` | `diff_compensation` | 3 |
| 1 ULP, FTZ true | `DivPrecision::Precision1UlpFtzTrue` | `precision_1ulp_ftz_true` | 4 |
| 0 ULP, FTZ true | `DivPrecision::Precision0UlpFtzTrue` | `precision_0ulp_ftz_true` | 5 |
| 0 ULP, FTZ false | `DivPrecision::Precision0UlpFtzFalse` | `precision_0ulp_ftz_false` | 6 |
| 1 ULP, FTZ false | `DivPrecision::Precision1UlpFtzFalse` | `precision_1ulp_ftz_false` | 7 |

`Default` and `Intrinsic` are two spellings of the native divide.  The
default-aware matcher accepts either spelling for a native graph, and an
absent `pto.vmi.vdiv` selector is the native default.

## Verifier matrix

The VPTO verifier follows the mainline acceptance rule.  `HighPrecision` keeps
its old f32 + `b32` requirement.

| Selector | f16 | f32 | f32 mask |
| --- | --- | --- | --- |
| `default` / `intrinsic` | native | native | ordinary op mask |
| `precision_1ulp_ftz_true` | native | native | ordinary op mask |
| `diff_compensation` | native | software | `b32` |
| `precision_0ulp_ftz_true` | rejected | software | `b32` |
| `precision_0ulp_ftz_false` | rejected | software | `b32` |
| `precision_1ulp_ftz_false` | rejected | software | `b32` |
| `high_precision` (legacy) | rejected | legacy software | `b32` |

The VMI verifier requires f32 for the software selectors, but accepts an
absent mask or a logical `pred` mask before mask assignment. The shared binary
verifier checks lane count, layout consistency, and concrete mask granularity;
mask assignment supplies b32 for f32. Unmasked VMIPAT graphs create an all-active
predicate. The legacy `high_precision` spelling is rejected by the new VMI API;
its existing physical/tile path remains available.

## Scalar and tile boundary integration

The implementation boundaries reuse the helpers that already exist in this
branch. They do not renumber the enum and do not change any VMIPAT software
graph.

Scalar `pto.divf`:

| Selector | Behaviour |
| --- | --- |
| `default` / `intrinsic` | native scalar divide |
| `high_precision` (legacy) | `SoftOps.div_float.div_f32_soft` |
| `precision_0ulp_ftz_true` | `SoftOps.div_float.div_f32_soft` |
| other mainline selectors | rejected in `DivFOp::verify()` |

The verifier accepts `precision_0ulp_ftz_true` only for `f32` without fastmath,
matching the legacy `high_precision` contract. `PTOExpandSoftLib` forwards the
actual token to the SoftLib runtime, which maps both software spellings to
`div_f32_soft`. The vector-only FTZ-false algorithms have no scalar counterpart
and stay rejected instead of silently degrading.

A5 tile `pto.tdiv` / `pto.tdivs`:

| Element | Selector | Behaviour |
| --- | --- | --- |
| f32 | `high_precision` (legacy) | `_div_ieee754_f32_impl` |
| f32 | `diff_compensation`, `precision_0ulp_ftz_true` | `div_vf32_soft` |
| f32 | `precision_0ulp_ftz_false`, `precision_1ulp_ftz_false` | rejected in the tile verifier |
| f16 | `high_precision`, `precision_1ulp_ftz_false` | `_div_ieee754_f16_impl` |
| f16 | `diff_compensation` | native divide |
| f16 | `precision_0ulp_ftz_true`, `precision_0ulp_ftz_false` | rejected in the tile verifier |
| i32 | any selector | exact integer helper; the selector is ignored |
| f16/f32 | `default`, `intrinsic`, `precision_1ulp_ftz_true` | native divide |

The f32 FTZ-false tile rows need `SoftOps.div_ieee754` and its
`div_vf32_ulp0_ftz_false` / `div_vf32_ulp1_ftz_false` wrappers, which this
branch does not carry. `TDivOp::verify()` and `TDivSOp::verify()` reject those
rows with a normal diagnostic, so they cannot reach a late
`NotImplementedError` in the Python template. This is a tile-boundary limit
only; the VMI selector domain is unchanged and still accepts all four f32
software selectors.

A5 tile `pto.trowexpanddiv` / `pto.tcolexpanddiv` share exactly the same
selector table and software helpers through the common `_expand_binary`
dispatch.  The row-expand template registers a second variant that accepts the
legacy compatibility `tmp` operand (and ignores it), so the frozen
`high_precision` + `tmp` form stays expandable instead of failing operand
binding.  The row and column verifiers apply the same early A5 selector
boundary as `pto.tdiv` / `pto.tdivs`.

Direct physical SoftLib execution for the new *vector* tokens remains a
separate contract and must not be inferred from VMI graph support. The scalar
`precision_0ulp_ftz_true` path is wired because it has a proven helper.

## VMIPAT native candidates

Every `pto.vmi.vdiv` candidate declares an exact `precisionType` predicate.
The native candidates cover:

* `intrinsic` for f16 and f32, including the frozen `default` spelling and an
  absent attribute;
* `precision_1ulp_ftz_true` for f16 and f32;
* `diff_compensation` for f16 only, where it is a native divide.

The existing f16/f32 layouts, masked/unmasked signatures, and mask shapes are
unchanged.  The 452 existing intrinsic signatures keep their identifiers; the
new selectors add explicit identifiers.

Software selectors do not match native candidates. Four f32 software selectors
register the same 226 layout/count/mask signatures as intrinsic f32 division.
`diff_compensation` and `precision_0ulp_ftz_true` expand the compensated graph;
the two FTZ-false selectors expand their respective IEEE graphs. Their costs
come from those graphs. Direct physical SoftLib execution for these new tokens
is a separate contract and must not be inferred from VMI graph support.

## Matcher contract

The shared predicate is serialized as

```text
enum_equals:<mnemonic>:<case>[|<alias>...]:<default-case>
```

and the C++ matcher parses the expected attribute and compares typed attributes.  An
absent attribute matches only when `default-case` is one of the accepted
spellings.  This keeps the rule generic: there is no vdiv-specific C++ branch
and no handwritten enum-value table.

## Backend evidence and f16 compatibility boundary

The installed CANN 9.2.0-beta.2 native `Reg::Div` and
`PRECISION_1ULP_FTZ_TRUE` probes emit identical `llvm.hivm.vdiv` calls for
f16 and f32. This establishes compiler dispatch, not measured hardware ULP or
FTZ behavior.

The f16 `diff_compensation` entry above preserves PTOAS mainline's native
mapping. It is not a compensated-f16 numerical guarantee. The installed
AscendC tile dispatch (`asc/impl/basic_api/dav_3510/kernel_operator_vec_binary_impl.h`)
groups `DIFF_COMPENSATION` with `PRECISION_0ULP_FTZ_TRUE`; the corresponding
register precision branch requires float/complex64. The scratch probe named
`probe_diff_compensation.cpp` actually instantiates that mapped
`PRECISION_0ULP_FTZ_TRUE` branch. Its f16 rejection is indirect evidence via
this source mapping, not a direct `DIFF_COMPENSATION` API test. Keep this
compatibility difference explicit when comparing reference implementations.

## Numerical evidence boundary

The selector names mirror mainline; they are not unconditional measured error
bounds. In particular, `diff_compensation` and `precision_0ulp_ftz_true` use the
unscaled compensated graph. Earlier host-model validation recorded a one-ULP
error for the smallest f32 subnormal divided by
three times that value: underflowed residuals tie and the previous neighbor differs
from the correctly rounded quotient. Dividing the smallest subnormal by itself
also selects the previous neighbor and has a one-ULP modeled error, matching
mainline. This residual limitation remains; the selector
name must not be used to claim unconditional correctly rounded division.
The earlier IEEE FTZ-false host-model checks were separate. These historical
checks do not establish hardware FTZ, exceptional-value, or inactive-lane behavior;
those require device or CA-model validation before claiming numerical closure.
