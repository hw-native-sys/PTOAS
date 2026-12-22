# 9. Type Conversion

> **Category:** Element-wise type conversion
> **Pipeline:** PIPE_V

This chapter documents the element-wise tile conversion instruction `pto.tcvt` and the rounding modes it uses.

---

## `RoundMode`

Rounding modes for `pto.tcvt`.

| Value | Int | Description |
|-------|-----|-------------|
| `NONE` | 0 | No rounding. |
| `RINT` | 1 | Round to nearest integer. |
| `ROUND` | 2 | Round `f16` away from zero. |
| `FLOOR` | 3 | Round toward negative infinity. |
| `CEIL` | 4 | Round toward positive infinity. |
| `TRUNC` | 5 | Truncate toward zero. |
| `ODD` | 6 | Round to odd. |
| `CAST_RINT` | 7 | Cast with round-to-nearest (default). |

**Attribute syntax:** `#pto<round_mode FLOOR>`

---

## `pto.tcvt`

- **syntax:**
```mlir
pto.tcvt ins(%src : !pto.tile_buf<...>)
         outs(%dst : !pto.tile_buf<...>)
         {rmode = #pto<round_mode ...>}
```
- **semantics:** `dst[i, j] = cast(src[i, j], rmode)` element-wise.

**Parameter Table:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `pto.tile_buf` | Source tile. |
| `dst` | `pto.tile_buf` | Destination tile (different element type). |
| `rmode` | `RoundModeAttr` | Default `CAST_RINT`. |

**Constraints:**

- `src`/`dst` must be shape/valid-region compatible.
- On A5, the `(src, dst)` element-type pair must be one of the supported pairs below; the verifier rejects out-of-table pairs up front because the underlying `castData` overloads (pto-isa `tcvt_common.hpp`) have no entry for them. A signless `iN` and `siN` are equivalent here (both lower to the C++ `intN_t` overload); `uiN` lowers to `uintN_t`.

| src | supported dst (A5) |
|-----|--------------------|
| `f32` | `f32`, `f16`, `bf16`, `i16`, `i32`, `i64`, `f8e4m3`, `f8e5m2`, `hif8` |
| `f16` | `f32`, `i32`, `i16`, `si8`, `ui8`, `hif8` |
| `bf16` | `f32`, `i32`, `f16`, `f4e1m2x2`, `f4e2m1x2` |
| `i16`/`si16` | `f16`, `f32`, `i32`, `ui8`, `ui32` |
| `i32`/`si32` | `f32`, `i16`, `ui16`, `i64`, `ui8` |
| `i64`/`si64` | `f32`, `i32` |
| `ui8` | `f16`, `ui16` |
| `si8` | `f16`, `si16`, `i32` |
| `ui32` | `ui8`, `ui16`, `si16` |
| `f8e4m3`/`f8e5m2` | `f32` |
| `hif8` | `f32` |
| `f4e1m2x2`/`f4e2m1x2` | `bf16`; `f4e2m1x2 -> f8e4m3` additionally via the dedicated register-LUT path |

- On A2/A3, low-precision element types are rejected; for the remaining normal-precision pairs this reference does not define extra legality rules. **Undefined behavior** on conversion pairs not supported by the target hardware; consult the A2/A3 hardware specs for legal pairs.

**Example:**

```mlir
pto.tcvt ins(%src : !pto.tile_buf<vec, 16x16xf32>)
         outs(%dst : !pto.tile_buf<vec, 16x16xf16>)
         {rmode = #pto<round_mode FLOOR>}
```
