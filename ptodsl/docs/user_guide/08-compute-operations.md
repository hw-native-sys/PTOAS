# 8. Compute Operations

Chapters 6 and 7 covered scalars, pointers, and data movement. This chapter covers everything that actually *computes* — arithmetic, math functions, reductions, comparisons, and matrix multiplication — organized by abstraction level: tile ops (L1), vector ops (L3 SIMD), and cube ops (L3 cube).

## 8.1 Tile-level compute (L1)

Tile compute ops are the primary arithmetic surface inside `@pto.jit`. They operate on `Tile` buffers in UB and follow a consistent pattern: each op reads one or more source tiles, optionally a scalar, and writes a destination tile. Shapes and valid regions must be compatible across all operands.

### 8.1.1 Binary tile-tile arithmetic

Element-wise operations between two tiles of the same shape.

#### `pto.tile.add(src0: Tile, src1: Tile, dst: Tile) -> None`
#### `pto.tile.sub(src0: Tile, src1: Tile, dst: Tile) -> None`
#### `pto.tile.mul(src0: Tile, src1: Tile, dst: Tile) -> None`
#### `pto.tile.max(src0: Tile, src1: Tile, dst: Tile) -> None`
#### `pto.tile.min(src0: Tile, src1: Tile, dst: Tile) -> None`
#### `pto.tile.addrelu(src0: Tile, src1: Tile, dst: Tile) -> None`

**Description**: Element-wise `dst[i,j] = src0[i,j] <op> src1[i,j]`.
For `addrelu`, `dst[i,j] = max(0, src0[i,j] + src1[i,j])`.
`addrelu` maps to the fused C220 `VADDRELU` path and is supported only for
A2/A3 VPTO kernels with `f32`, `f16`, or `i16` tile elements.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src0` | `Tile` | First source tile |
| `src1` | `Tile` | Second source tile |
| `dst` | `Tile` | Destination tile (must be pre-allocated, shape-compatible) |

**Returns**: None (writes to `dst`).

**Example**:

```python
pto.tile.add(a_tile, b_tile, o_tile)
pto.tile.mul(scale_tile, data_tile, scaled_tile)
```

---

#### `pto.tile.div(src0: Tile, src1: Tile, dst: Tile, *, precision: str = "intrinsic") -> None`

**Description**: Element-wise division. `precision` names an AscendC `DivAlgo`
algorithm; see [Division algorithms](#division-algorithms) for the full list and
the per-type support matrix.

`div_precision` remains accepted temporarily for compatibility and emits a
`PTODSLDeprecationWarning`; use `precision` for new code. The same migration
applies to the operation-specific precision keywords for `exp`, `log`, `sqrt`,
`rsqrt`, and `recip`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src0` | `Tile` | Numerator tile |
| `src1` | `Tile` | Denominator tile |
| `dst` | `Tile` | Destination tile |
| `precision` | `str` | Division algorithm, default `"intrinsic"` |

**Returns**: None.

---

#### `pto.tile.addc(src0: Tile, src1: Tile, src2: Tile, dst: Tile) -> None`
#### `pto.tile.subc(src0: Tile, src1: Tile, src2: Tile, dst: Tile) -> None`

**Description**: Fused ternary element-wise arithmetic:

```text
addc: dst[i,j] = src0[i,j] + src1[i,j] + src2[i,j]
subc: dst[i,j] = src0[i,j] - src1[i,j] + src2[i,j]
```

Both are IR contract ops: the emitc side decomposes them into two
TADD/TADDS (TSUB/TSUBS) executions.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src0` | `Tile` | First source tile |
| `src1` | `Tile` | Second source tile |
| `src2` | `Tile` | Third source tile |
| `dst` | `Tile` | Destination tile (same element type and valid shape as the sources) |

**Returns**: None.

---

### Division algorithms

`pto.tile.div`, `pto.tdivs`, `pto.trowexpanddiv`, `pto.tcolexpanddiv`, `pto.vdiv`
and `pto.div` share one selector: the AscendC `DivAlgo` algorithm name. The
default `intrinsic` is the ordinary hardware divide and is elided from the
printed IR. The tile forms expand the software algorithms inline (the sequences
are pointwise), so none of them needs a `tmp` operand.

| `precision` | AscendC `DivAlgo` | A5 f32 lowering | Element types | `tmp`/mask requirement |
| --- | --- | --- | --- | --- |
| `"intrinsic"` | `INTRINSIC` | one native vector divide | any supported element type | none |
| `"diff_compensation"` | `DIFF_COMPENSATION` | compensated residual search (same sequence as `precision_0ulp_ftz_true`) | f32 | `b32` mask; no `tmp` needed |
| `"precision_1ulp_ftz_true"` | `PRECISION_1ULP_FTZ_TRUE` | one native vector divide | any supported element type | none |
| `"precision_0ulp_ftz_true"` | `PRECISION_0ULP_FTZ_TRUE` | 21-op residual search (`DivPrecisionImpl`) | f32 only | `b32` mask; no `tmp` needed |
| `"precision_0ulp_ftz_false"` | `PRECISION_0ULP_FTZ_FALSE` | normalise + residual search + IEEE rounding | f32 only | `b32` mask; no `tmp` needed |
| `"precision_1ulp_ftz_false"` | `PRECISION_1ULP_FTZ_FALSE` | normalise + single divide + IEEE rounding | f32 only | `b32` mask; no `tmp` needed |

The shorthand spellings `"0ulp_ftz_true"`, `"0ulp_ftz_false"` and
`"1ulp_ftz_false"` are accepted as well. The correctly rounded scalar
`pto.div` only supports `"intrinsic"` and `"precision_0ulp_ftz_true"`.

**FTZ and ULP semantics.**

* `ftz_true` keeps the native flush-to-zero behaviour: subnormal operands and
  results are flushed, and no subnormal re-scaling is emitted.
* `ftz_false` multiplies subnormal operands by `2^23`, divides in the normalised
  domain and re-applies the exponent, so subnormal inputs and gradual underflow
  are preserved (the shift-out rounding is done explicitly).
* `0ulp` means the quotient is the nearest representable value: the residual of
  the hardware quotient and of its two bit neighbours is compared and the
  smallest one wins. An exact tie takes the lower neighbour (`z - 1`), matching
  the reference `vcmp_lt` + `vsel(z, z, zPre)` sequence; there is no
  round-half-even tie breaking.
* The 0-ULP implementations use the **unscaled** sequence (21 instructions for
  `precision_0ulp_ftz_true`, 96/131 for the two FTZ-false variants). The
  `dav_3510` reference additionally pre-scales both operands by `2^k` when the
  dividend exponent is below −64 (+11 instructions); that block is intentionally
  omitted for throughput, and it matches the AscendC template the ASC backend
  compiles today. Under flush-to-zero the residual of extremely small dividends
  (exponent below about −102) can be flushed, in which case the tie rule keeps
  `z - 1` and the result may sit one ULP away from the native divide — use
  `precision_0ulp_ftz_false` when that corner must be exact.
* `1ulp` routes the normalised quotient through a single hardware divide and
  only fixes the subnormal rounding, so the result can be up to one ULP away
  from the nearest value (in practice the hardware divide is usually already
  correctly rounded).

**Migration from `HighPrecision`.** `high_precision` was removed; replace it as
follows:

| Old value | New value |
| --- | --- |
| `precision=pto.DivPrecision.HighPrecision` on `pto.vdiv` / `pto.div` | `precision="precision_0ulp_ftz_true"` |
| `div_precision="high_precision"` on `pto.tile.div` / `tdivs` / `rowexpanddiv` / `colexpanddiv` | `div_precision="precision_0ulp_ftz_false"` |

The tile path historically used the IEEE-754 0-ULP implementation, hence the
different target value.

---

### 8.1.2 Tile-scalar arithmetic

Element-wise operations between a tile and a scalar.

#### `pto.tile.adds(src: Tile, scalar: ScalarType, dst: Tile) -> None`
#### `pto.tile.subs(src: Tile, scalar: ScalarType, dst: Tile) -> None`
#### `pto.tile.muls(src: Tile, scalar: ScalarType, dst: Tile) -> None`
#### `pto.tile.maxs(src: Tile, scalar: ScalarType, dst: Tile) -> None`
#### `pto.tile.mins(src: Tile, scalar: ScalarType, dst: Tile) -> None`

**Description**: Element-wise `dst[i,j] = src[i,j] <op> scalar`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile |
| `scalar` | `ScalarType` | Scalar operand (Python number or PTO scalar) |
| `dst` | `Tile` | Destination tile |

**Returns**: None.

---

#### `pto.tile.addsc(src0: Tile, scalar: ScalarType, src1: Tile, dst: Tile) -> None`
#### `pto.tile.subsc(src0: Tile, scalar: ScalarType, src1: Tile, dst: Tile) -> None`

**Description**: Fused tile-scalar-tile arithmetic:

```text
addsc: dst[i,j] = src0[i,j] + scalar + src1[i,j]
subsc: dst[i,j] = src0[i,j] - scalar + src1[i,j]
```

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src0` | `Tile` | First source tile |
| `scalar` | `ScalarType` | Scalar operand (Python number or PTO scalar) |
| `src1` | `Tile` | Second source tile |
| `dst` | `Tile` | Destination tile (same element type and valid shape as the sources) |

**Returns**: None.

---

#### `pto.tile.axpy(src: Tile, scalar: ScalarType, dst: Tile) -> None`

**Description**: Scaled accumulate: `dst[i,j] += src[i,j] * scalar`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile |
| `scalar` | `ScalarType` | Scalar multiplier |
| `dst` | `Tile` | Destination tile, read and written in place |

**Returns**: None.

---

#### `pto.tile.divs(src: Tile, scalar: ScalarType, dst: Tile, *, precision: Precision = Precision.Default) -> None`

**Description**: Element-wise tile-scalar division:
`dst[i,j] = src[i,j] / scalar`.

---

### 8.1.2a Tile movement between domains

#### `pto.tile.mov(src: Tile, dst: Tile, *, mode=None) -> None`

**Description**: Moves data between compatible tile domains without going
through GM. This is the tile-domain transfer surface used when a workflow needs
to stage data from one tile contract into another, for example UB → MAT before
a Cube-kind TileOp consumes the result.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile |
| `dst` | `Tile` | Destination tile |
| `mode` | implementation-defined or `None` | Optional transfer mode used only for specialized backend paths |

**Returns**: None.

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"flash_attention.l1_tiles","symbol":"flash_attention_l1_tiles_probe","compile":{"BLOCK_Q":128,"BLOCK_KV":128,"HEAD_DIM":128}} -->
```python
p_tile = pto.alloc_tile(shape=[Br, Bc], dtype=pto.f32, valid_shape=[full_br, full_bc])
p_mat = pto.alloc_tile(
    shape=[Br, Bc],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.MAT,
    valid_shape=[full_br, full_bc],
    blayout="ColMajor",
    slayout="RowMajor",
)
pto.tile.mov(p_tile, p_mat)
```

---

#### `pto.tile.prefetch(src: PartitionTensorView, dst: Tile) -> None`

**Description**: `pto.tprefetch ins(src) outs(dst)` – prefetches global data
described by the partition view `src` into the local tile buffer `dst`.
Unlike most PTO intrinsics, TPREFETCH does not carry implicit
`TSYNC(wait_events...)` semantics, so pair it with an explicit
`pto.tile.sync` when the consumer must wait.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `PartitionTensorView` | Global-memory partition view to prefetch from |
| `dst` | `Tile` | Local tile buffer that receives the data (DPS destination) |

**Returns**: None.

```python
view = pto.make_tensor_view(
    src_ptr,
    shape=[pto.const(16), pto.const(16)],
    strides=[pto.const(16), pto.const(1)],
)
part = pto.partition_view(
    view,
    offsets=[pto.const(0), pto.const(0)],
    sizes=[pto.const(16), pto.const(16)],
)
tile = pto.alloc_tile(shape=[16, 16], dtype=pto.f16, valid_shape=[16, 16])
pto.tile.prefetch(part, tile)
```

---

### 8.1.2b Tile remainder and fmod

#### `pto.tile.rem(src0: Tile, src1: Tile, dst: Tile, *, tmp: Tile | None = None, precision: Precision = Precision.Default) -> None`
#### `pto.tile.rems(src: Tile, scalar: ScalarType, dst: Tile, *, tmp: Tile | None = None) -> None`
#### `pto.tile.fmod(src0: Tile, src1: Tile, dst: Tile, *, precision: Precision = Precision.Default) -> None`
#### `pto.tile.fmods(src: Tile, scalar: ScalarType, dst: Tile) -> None`

**Description**: Computes the element-wise remainder. `rem`/`rems` floor the
quotient, `fmod`/`fmods` truncate it toward zero; on integer element types the
two families coincide. The binary form uses two tiles; the scalar form divides
each source element by the scalar.

**Semantics**:

```text
rem(src0, src1):   dst[i,j] = src0[i,j] - floor(src0[i,j] / src1[i,j]) * src1[i,j]
rems(src, scalar): dst[i,j] = src[i,j]  - floor(src[i,j]  / scalar)   * scalar
fmod(src0, src1):  dst[i,j] = src0[i,j] - trunc(src0[i,j] / src1[i,j]) * src1[i,j]
fmods(src, scalar):dst[i,j] = src[i,j]  - trunc(src[i,j]  / scalar)   * scalar
```

On floating-point element types the two families differ in sign: `rem`/`rems`
floor the quotient, so the remainder takes the sign of the **divisor**, while
`fmod`/`fmods` truncate and the remainder takes the sign of the **dividend**.

On integer element types `rem`/`rems` and `fmod`/`fmods` produce identical
results: integer division already truncates toward zero and no rounding step is
applied, so both families compute the truncated remainder and the result takes
the sign of the dividend.

A5 element type support:

| Operation | A5 element types |
|-----------|------------------|
| `rem` | `f32`, `f16`, `i16`, `ui16`, `i32`, `ui32` |
| `rems` | `f32`, `f16`, `i16`, `i32` |
| `fmod` | `f32`, `f16`, `i16`, `ui16`, `i32`, `ui32` |
| `fmods` | `f32`, `f16`, `i16`, `i32` |

The scalar forms exclude unsigned element types because the op's scalar operand
rejects them during verification, not because the templates are missing.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src0`, `src1`, `src` | `Tile` | Row-major source tile(s) with matching valid shapes |
| `scalar` | `ScalarType` | Scalar whose type matches `src` |
| `dst` | `Tile` | Row-major destination tile with the same valid shape as the source |
| `tmp` | `Tile` or `None` | Optional scratch-tile override. When omitted, the compiler materializes the target-appropriate scratch tile. |
| `precision` | `Precision` | `Default` or `HighPrecision`; applies to the binary `rem` and `fmod` forms |

The binary operation requires a scratch tile in the target contract; callers
normally omit `tmp` unless they need to control that scratch tile explicitly.

**Example**:

```python
pto.tile.rem(a_tile, b_tile, remainder_tile)
pto.tile.rems(a_tile, 3.0, remainder_tile)
pto.tile.fmod(a_tile, b_tile, remainder_tile)
pto.tile.fmods(a_tile, 3.0, remainder_tile)
```

---

### 8.1.3 Unary math

Single-source element-wise math functions.

#### `pto.tile.exp(src: Tile, dst: Tile, *, precision: Precision = Precision.Default) -> None`
#### `pto.tile.log(src: Tile, dst: Tile, *, precision: Precision = Precision.Default) -> None`
#### `pto.tile.sqrt(src: Tile, dst: Tile, *, precision: Precision = Precision.Default) -> None`
#### `pto.tile.rsqrt(src: Tile, dst: Tile, *, precision: Precision = Precision.Default) -> None`
#### `pto.tile.recip(src: Tile, dst: Tile, *, precision: Precision = Precision.Default) -> None`

**Description**: Element-wise `exp`, `ln`, `sqrt`, `1/sqrt`, `1/x`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile |
| `dst` | `Tile` | Destination tile |
| `precision` | `Precision` | `Default` or `HighPrecision` |

**Returns**: None.

---

#### `pto.tile.abs(src: Tile, dst: Tile) -> None`
#### `pto.tile.neg(src: Tile, dst: Tile) -> None`

**Description**: Element-wise absolute value and negation. No precision mode attribute.

---

#### `pto.tile.pow(base: Tile, exp: Tile, dst: Tile, *, tmp: Tile | None = None, precision: str = "default") -> None`
#### `pto.tile.pows(src: Tile, scalar: ScalarType, dst: Tile, *, tmp: Tile | None = None, precision: str = "default") -> None`

**Description**: Element-wise power with a tile exponent (`pow`) or a scalar
exponent (`pows`): `dst[i,j] = pow(base[i,j], exp[i,j])` /
`dst[i,j] = pow(src[i,j], scalar)`.

`tmp` is the backend scratch tile used by the floating-point lowering path:
it is **required** when the element type is floating-point or when
`precision="high_precision"`, and must be omitted for the pure integer path.
`precision` selects `"default"` or `"high_precision"`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `base` / `src` | `Tile` | Base tile |
| `exp` | `Tile` | Exponent tile (`pow` only) |
| `scalar` | `ScalarType` | Scalar exponent (`pows` only) |
| `dst` | `Tile` | Destination tile |
| `tmp` | `Tile \| None` | Scratch tile for the floating-point lowering path |
| `precision` | `str` | `"default"` or `"high_precision"` |

**Returns**: None.

---

### 8.1.4 Activation

#### `pto.tile.relu(src: Tile, dst: Tile) -> None`

**Description**: `dst[i,j] = max(0, src[i,j])`. Supported on f16, f32, i32.

#### `pto.tile.lrelu(src: Tile, slope: float, dst: Tile) -> None`

**Description**: Leaky ReLU — `dst[i,j] = src[i,j] >= 0 ? src[i,j] : slope * src[i,j]`.

#### `pto.tile.prelu(src0: Tile, src1: Tile, dst: Tile, *, tmp: Tile | None = None) -> None`

**Description**: Parametric ReLU with a per-element slope tile: `dst[i,j] =
src0[i,j] >= 0 ? src0[i,j] : src0[i,j] * src1[i,j]`. The optional `tmp` is an
explicit scratch-tile override. When omitted, the compiler materializes the
target-specific scratch tile required by the selected architecture.

#### `pto.tile.random(key0: Scalar, key1: Scalar, counter0: Scalar, counter1: Scalar, counter2: Scalar, counter3: Scalar, dst: Tile, *, rounds: int = 10) -> None`

**Description**: Generates A5 Philox random words into `dst`. Every key and
counter operand must be a runtime signless `i32` scalar. `rounds` is a
compile-time Python integer and must be `7` or `10`.

---

### 8.1.5 Row and column reductions

Reductions collapse one dimension of a 2D tile, producing a tile with one row or one column.

#### Row reductions

#### `pto.tile.rowsum(src: Tile, dst: Tile, *, tmp: Tile | None = None) -> None`
#### `pto.tile.rowmax(src: Tile, dst: Tile, *, tmp: Tile | None = None) -> None`
#### `pto.tile.rowmin(src: Tile, dst: Tile, *, tmp: Tile | None = None) -> None`
#### `pto.tile.rowprod(src: Tile, dst: Tile, *, tmp: Tile | None = None) -> None`
#### `pto.tile.rowargmax(src: Tile, dst_idx: Tile, dst_val: Tile | None = None, *, tmp: Tile | None = None) -> None`
#### `pto.tile.rowargmin(src: Tile, dst_idx: Tile, dst_val: Tile | None = None, *, tmp: Tile | None = None) -> None`

**Description**: For each row `i`, `dst_idx[i, 0]` receives the column index of the extremum. If `dst_val` is supplied, it also receives the maximum or minimum value. Omitting `dst_val` preserves index-only behavior. `tmp` is keyword-only and optional; when omitted, the compiler supplies the required scratch tile.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile (`[rows, cols]`) |
| `dst_idx` | `Tile` | Index destination (`[rows, 1]`, with `i32` or `ui32` elements) |
| `dst_val` | `Tile` or `None` | Optional value destination (`[rows, 1]`, with the same element type as `src`) |
| `tmp` | `Tile | None` | Optional scratch tile for intermediate reduction state; when omitted, PTODSL synthesizes a matching scratch tile automatically |

**Returns**: None.

---

#### Column reductions

#### `pto.tile.colsum(src: Tile, dst: Tile) -> None`
#### `pto.tile.colmax(src: Tile, dst: Tile) -> None`
#### `pto.tile.colmin(src: Tile, dst: Tile) -> None`
#### `pto.tile.colprod(src: Tile, dst: Tile) -> None`
#### `pto.tile.colargmax(src: Tile, dst_idx: Tile, dst_val: Tile | None = None, *, tmp: Tile | None = None) -> None`
#### `pto.tile.colargmin(src: Tile, dst_idx: Tile, dst_val: Tile | None = None, *, tmp: Tile | None = None) -> None`

**Description**: `colsum`, `colmax`, `colmin`, and `colprod` reduce each column to `dst[0, j]`. `colargmax` and `colargmin` write the row index to `dst_idx[0, j]`, and also write the extremum value when `dst_val` is supplied. Omitting `dst_val` preserves index-only behavior. For arg reductions, `tmp` is keyword-only and optional; the compiler supplies the required scratch tile when it is omitted.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile (`[rows, cols]`) |
| `dst` | `Tile` | Destination tile (`[1, cols]`) |
| `dst_idx` | `Tile` | Arg-reduction index destination (`[1, cols]`) |
| `dst_val` | `Tile` or `None` | Optional arg-reduction value destination (`[1, cols]`) |
| `tmp` | `Tile` or `None` | Optional scratch tile for arg reductions |

For column arg reductions, index-only mode uses `i32` or `ui32` indices. Value-and-index mode supports `f16`, `f32`, `ui16`, and `ui32` sources; the index width matches the source element width, and `dst_val` has the source element type.

**Returns**: None.

---

### 8.1.6 Sort and gather

Tile sort/gather ops expose the building blocks used by TopK-style pipelines.
They are thin wrappers over the PTO tile operations and inherit the same shape
and dtype constraints as the underlying IR.

#### `pto.tile.interleave(src0: Tile, src1: Tile, dst0: Tile, dst1: Tile) -> None`

**Description**: Interleaves `src0` and `src1` and splits the result into
`dst0` and `dst1`. All four tiles use the same valid shape.

#### `pto.tile.deinterleave(src: Tile, dst0: Tile, dst1: Tile, *, src1: Tile | None = None) -> None`

**Description**: De-interleave into two destination tiles. The single-source
form produces destinations whose valid column count is half the source count;
the two-source form (`src1`) de-interleaves a matching pair of source tiles.

#### `pto.tile.concatidx(src0: Tile, src1: Tile, src0_idx: Tile, src1_idx: Tile, dst: Tile) -> None`

**Description**: Concatenates `src0` and `src1` along the column dimension
with per-row index control: the `i32` index tiles (`[rows, 1]` valid shape)
carry, per row, how many columns to copy from each source.

```python
# copy up to idx0/r and idx1/r columns per row r from a_tile and b_tile
pto.tile.concatidx(a_tile, b_tile, idx0_tile, idx1_tile, out_tile)
```

---

#### `pto.tile.sort32(src: Tile, idx: Tile, dst: Tile, *, tmp: Tile | None = None) -> None`

**Description**: Sorts 32-element blocks from `src` using explicit original
column indices from `idx`, writing interleaved score/index records into `dst`.
When the hardware format requires scratch storage, pass `tmp`.

#### `pto.tile.mrgsort(src: Tile | Sequence[Tile], dst: Tile | Sequence[Tile], block_len: ScalarType | None = None, *, tmp: Tile | None = None, excuted: Any | None = None, exhausted: bool | None = None) -> None`

**Description**: Merge-sort tile records. The common TopK format is
`pto.tile.mrgsort(src, dst, block_len)`, where `block_len` is the current merge
block length. Multi-list forms can pass `src`/`dst` sequences together with
`tmp` and `excuted`.

#### `pto.tile.gather(src: Tile, dst: Tile, *, mask_pattern: str | None = None, axis: str | None = None, indices: Tile | None = None, tmp: Tile | None = None, cdst: Tile | None = None, k_value: ScalarType | None = None, cmp_mode: CmpMode | str | None = None, offset: int | None = None) -> None`

**Description**: Gathers/selects tile elements. For TopK extraction from an
interleaved `(score, index)` sort buffer, use `mask_pattern="P0101"` for score
slots and `mask_pattern="P1010"` for index slots. Supported tile mask patterns
are `P0101`, `P1010`, `P0001`, `P0010`, `P0100`, `P1000`, and `P1111`.
When using `mask_pattern`, `axis` must be specified as `"row"` or `"col"` to
indicate the direction of mask expansion.

**Example**:

```python
pto.tile.sort32(src_tile, index_tile, sort_tile)
pto.tile.mrgsort(sort_tile, tmp_sort_tile, pto.const(64, dtype=pto.i32))
pto.tile.gather(tmp_sort_tile, top_scores, mask_pattern="P0101", axis="row")
pto.tile.gather(tmp_sort_tile, top_indices, mask_pattern="P1010", axis="row")
```

#### `pto.tile.gatherb(src: Tile, offsets: Tile, dst: Tile) -> None`

**Description**: Gathers 32-byte source blocks into a destination tile. Each
element of `offsets` is a 32-byte-aligned byte address relative to the source UB
base and selects one complete block. Use `pto.tile.gather` for arbitrary scalar
element indices.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile containing the data to gather from |
| `offsets` | `Tile` | Compact 32-bit integer tile containing source block addresses |
| `dst` | `Tile` | Destination tile |

**Returns**: None

**Constraints**:

- On A2/A3, `src` and `dst` must have the same valid shape.
- On A2/A3, `dst` and `offsets` must use row-major layout and `dst` elements
  must be 2 or 4 bytes.
- `offsets` must have a 32-bit integer dtype.
- On A2/A3, `offsets.v_row` equals `dst.v_row`. Its valid column count is
  `ceil(dst.v_col / (32 / sizeof(dst element)))`, rounded up to a multiple of
  eight addresses.
- Allocated row widths are physical strides and may exceed valid widths.

**Example**:

```python
pto.tile.gatherb(src_tile, offset_tile, dst_tile)
```

The low-level aliases `pto.tsort32`, `pto.tmrgsort`, `pto.tgather`, and
`pto.tgatherb` are also available when a kernel needs to bypass the `pto.tile`
namespace.

---

#### `pto.tile.scatter(src: Tile, dst: Tile, *, indexes: Tile | None = None, axis: str | None = None, mask_pattern: str | None = None) -> None`

**Description**: Scatters elements from `src` into `dst`. Two modes are available:

**Index mode** (pass `indexes`, omit `mask_pattern`): Each element `src[i, j]` is written to `dst` at the column offset specified by `indexes[i, j]`. The destination tile is zero-initialized before scattering. Uses `pto.vscatter` under the hood.

**Mask-pattern mode** (pass `mask_pattern` and `axis`, omit `indexes`): Elements from `src` are scattered into `dst` with a regular spacing pattern controlled by `mask_pattern` and `axis`. The destination tile is zero-initialized before scattering.

- `axis="row"`: source elements are scattered across columns within each row, interleaved with zeros according to the mask pattern.
- `axis="col"`: source elements are scattered across rows within each column, placed at strided row positions.

Supported mask patterns:

| Pattern | Row semantics (elements placed at column multiples) | Column semantics (stride, start) |
|---------|------------------------------------------------------|----------------------------------|
| `P1111` | Direct copy (no interleaving) | Direct copy (stride=1, start=0) |
| `P0101` | Every 2nd col, starting at 0 | stride=2, start=0 |
| `P1010` | Every 2nd col, starting at 1 | stride=2, start=1 |
| `P0001` | Every 4th col, starting at 0 | stride=4, start=0 |
| `P0010` | Every 4th col, starting at 1 | stride=4, start=1 |
| `P0100` | Every 4th col, starting at 2 | stride=4, start=2 |
| `P1000` | Every 4th col, starting at 3 | stride=4, start=3 |

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile containing data to scatter |
| `dst` | `Tile` | Destination tile (zero-initialized, then receives scattered data) |
| `indexes` | `Tile | None` | Index tile specifying per-element column offsets. dtype: `i16`/`ui16` for i8/ui8/i16/ui16/f16/bf16 data; `i32`/`ui32` for i32/ui32/f32 data (index mode) |
| `axis` | `str | None` | Scatter direction: `"row"` or `"col"` (mask-pattern mode) |
| `mask_pattern` | `str | None` | Spacing pattern: `"P1111"`, `"P0101"`, `"P1010"`, `"P0001"`, `"P0010"`, `"P0100"`, or `"P1000"` (mask-pattern mode) |

**Returns**: None (writes to `dst`).

**Constraints**:

- A5 target only.
- Supported element types: `i8`, `i16`, `i32`, `ui8`, `ui16`, `ui32`, `f16`, `bf16`, `f32`.
- Index mode: `indexes` must have `i16`/`ui16` dtype when data dtype is i8/ui8/i16/ui16/f16/bf16, or `i32`/`ui32` dtype when data dtype is i32/ui32/f32, and the same shape as `src`.
- Mask-pattern mode: exactly one of `axis` and `mask_pattern` must be provided together; `indexes` must not be set.
- `dst` must use row-major layout in UB memory space.
- Runs on `PIPE_V` (vector pipe).

**Example** — index-mode scatter:

```python
src_tile = pto.alloc_tile(shape=[4, 32], dtype=pto.f32)
dst_tile = pto.alloc_tile(shape=[4, 32], dtype=pto.f32)
idx_tile = pto.alloc_tile(shape=[4, 32], dtype=pto.i32)
pto.tile.scatter(src_tile, dst_tile, indexes=idx_tile)
```

**Example** — mask-pattern scatter along rows:

```python
src_tile = pto.alloc_tile(shape=[4, 32], dtype=pto.f16)
dst_tile = pto.alloc_tile(shape=[4, 64], dtype=pto.f16)
pto.tile.scatter(src_tile, dst_tile, axis="row", mask_pattern="P0101")
```

**Example** — mask-pattern scatter along columns:

```python
src_tile = pto.alloc_tile(shape=[4, 32], dtype=pto.f32)
dst_tile = pto.alloc_tile(shape=[16, 32], dtype=pto.f32)
pto.tile.scatter(src_tile, dst_tile, axis="col", mask_pattern="P0010")
```

The low-level alias `pto.tscatter` is also available when a kernel needs to bypass the `pto.tile` namespace.

---

#### `pto.tile.mgather(mem, idx: Tile, dst: Tile, *, coalesce: str, scratch=None, gather_oob=None) -> None`

**Description**: `pto.mgather ins(mem, idx) outs(dst)` – indexed gather-load
from a global-memory table into a tile, driven by per-element indices held in
the `idx` tile. `coalesce` selects the addressing mode:

- `"row"`: one index per row (row-coalesced load).
- `"elem"`: one index per element; the GM → L1 (MAT tile) form additionally
  requires a contiguous GM `scratch` workspace used to stage the gathered
  elements before the bulk copy.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `mem` | `PartitionTensorView` | Global-memory table to gather from |
| `idx` | `Tile` | Per-element (or per-row) index tile |
| `dst` | `Tile` | Destination tile (UB `vec` tile by default; an L1 `mat` tile in NZ layout selects the GM → L1 path) |
| `coalesce` | `str` | `"row"` or `"elem"` addressing mode (required) |
| `scratch` | `PartitionTensorView \| None` | Contiguous GM staging workspace, required by the GM → L1 `elem`-coalesced path |
| `gather_oob` | `str \| None` | Out-of-bounds handling: `"undefined"` (default), `"clamp"`, `"wrap"`, or `"zero"` |

**Returns**: None.

```python
view = pto.make_tensor_view(src_ptr, shape=[pto.const(32), pto.const(32)],
                            strides=[pto.const(32), pto.const(1)])
table = pto.partition_view(view, offsets=[pto.const(0), pto.const(0)],
                           sizes=[pto.const(32), pto.const(32)])
idx = pto.alloc_tile(shape=[32, 32], dtype=pto.i32, valid_shape=[32, 32])
dst = pto.alloc_tile(shape=[32, 32], dtype=pto.f32, valid_shape=[32, 32])
pto.tile.mgather(table, idx, dst, coalesce="row")
```

---

#### `pto.tile.mscatter(src: Tile, idx: Tile, mem, *, coalesce=None, atomic_op=None, oob=None, conflict=None) -> None`

**Description**: `pto.mscatter ins(src, idx) outs(mem)` – indexed scatter-store
from a tile into a global-memory table, using the per-element indices held in
`idx`. The dual of `pto.tile.mgather`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile whose elements are stored |
| `idx` | `Tile` | Per-element index tile |
| `mem` | `PartitionTensorView` | Global-memory table to scatter into (DPS destination) |
| `coalesce` | `str \| None` | `"row"` or `"elem"` addressing mode (inferred when omitted) |
| `atomic_op` | `str \| None` | Atomic update: `"none"` (default), `"add"`, `"max"`, or `"min"` |
| `oob` | `str \| None` | Out-of-bounds handling: `"undefined"` (default), `"skip"`, `"clamp"`, or `"wrap"` |
| `conflict` | `str \| None` | Same-address conflict policy: `"default"` or `"last"` |

**Returns**: None.

```python
pto.tile.mscatter(src, idx, table, coalesce="elem")
```

---

### 8.1.7 Broadcast and expansion

Expansion ops take a narrow source (scalar, row vector, or column vector) and broadcast it to a full tile shape. They are useful for applying per-row or per-column coefficients to a tile.

#### Scalar broadcast

#### `pto.tile.expands(scalar: ScalarType, dst: Tile) -> None`

**Description**: `dst[i,j] = scalar` — fills every element of `dst` with the same scalar value.

---

#### Row expansion

#### `pto.tile.rowexpand(src: Tile, dst: Tile) -> None`

**Description**: `dst[row, col] = src[row, 0]` — broadcasts each row's single value across all columns of `dst`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile (`[rows, 1]`) |
| `dst` | `Tile` | Destination tile (`[rows, cols]`) |

**Returns**: None.

---

#### Column expansion

#### `pto.tile.colexpand(src: Tile, dst: Tile) -> None`

**Description**: `dst[row, col] = src[0, col]` — broadcasts each column's single value across all rows of `dst`.

---

#### Row-expand arithmetic

These combine broadcasting with an arithmetic operation: `src1` is a per-row coefficient tile (`[rows, 1]`) that gets expanded row-wise before the element-wise op with `src0`.

| Op | Semantics |
|----|-----------|
| `pto.tile.rowexpandadd(src0, src1, dst)` | `dst = src0 + expand_rows(src1)` |
| `pto.tile.rowexpandsub(src0, src1, dst)` | `dst = src0 - expand_rows(src1)` |
| `pto.tile.rowexpandmul(src0, src1, dst)` | `dst = src0 * expand_rows(src1)` |
| `pto.tile.rowexpanddiv(src0, src1, dst)` | `dst = src0 / expand_rows(src1)` (f-only) |
| `pto.tile.rowexpandmax(src0, src1, dst)` | `dst = max(src0, expand_rows(src1))` |
| `pto.tile.rowexpandmin(src0, src1, dst)` | `dst = min(src0, expand_rows(src1))` |
| `pto.tile.rowexpandexpdif(src0, src1, dst)` | `dst = exp(src0 - expand_rows(src1))` (f-only) |

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src0` | `Tile` | Full-shape source tile (`[rows, cols]`) |
| `src1` | `Tile` | Per-row coefficient tile (`[rows, 1]`) |
| `dst` | `Tile` | Destination tile (`[rows, cols]`) |

**Returns**: None.

**Example** — apply per-row scale and bias:

```python
# alpha_tile: [rows, 1], beta_tile: [rows, 1], data_tile: [rows, cols]
pto.tile.rowexpandmul(data_tile, alpha_tile, scaled_tile)
pto.tile.rowexpandadd(scaled_tile, beta_tile, result_tile)
```

---

#### Column-expand arithmetic

Same pattern as row-expand arithmetic, but `src1` is a per-column coefficient tile (`[1, cols]`):

| Op | Semantics |
|----|-----------|
| `pto.tile.colexpandadd(src0, src1, dst)` | `dst = src0 + expand_cols(src1)` |
| `pto.tile.colexpandsub(src0, src1, dst)` | `dst = src0 - expand_cols(src1)` |
| `pto.tile.colexpandmul(src0, src1, dst)` | `dst = src0 * expand_cols(src1)` |
| `pto.tile.colexpanddiv(src0, src1, dst)` | `dst = src0 / expand_cols(src1)` (f-only) |
| `pto.tile.colexpandmax(src0, src1, dst)` | `dst = max(src0, expand_cols(src1))` |
| `pto.tile.colexpandmin(src0, src1, dst)` | `dst = min(src0, expand_cols(src1))` |
| `pto.tile.colexpandexpdif(src0, src1, dst)` | `dst = exp(src0 - expand_cols(src1))` (f-only) |

---

### 8.1.8 Selection

#### `pto.tile.sel(mask: Tile, src0: Tile, src1: Tile, dst: Tile, *, tmp: Tile | None = None) -> None`

**Description**: Element-wise ternary: `dst[i,j] = mask[i,j] ? src0[i,j] : src1[i,j]`. The `mask` is an integer tile where zero means false and non-zero means true. `tmp` is an optional scratch tile override; when omitted, PTODSL synthesizes any architecture-specific scratch tile automatically.

#### `pto.tile.sels(mask: Tile, src: Tile, scalar: ScalarType, dst: Tile, *, tmp: Tile | None = None) -> None`

**Description**: Element-wise select with scalar fallback: `dst[i,j] = mask[i,j] ? src[i,j] : scalar`. As with `tile.sel`, `tmp` is optional and PTODSL synthesizes any required scratch tile automatically when it is omitted.

#### `pto.tile.partsel(mask: Tile, src0: Tile, src1: Tile, dst: Tile, *, tmp: Tile | None = None) -> None`

**Description**: Select between two tiles with differing physical views:
`dst[i,j] = mask[i,j] ? src0[i,j] : src1[i,j]`. Unlike `tile.sel`, `dst`,
`src0`, and `src1` may use different physical tile types (backing width /
row stride / offset); they must share the element type, use row-major
layout, and cover the destination valid region. No broadcasting, dtype
conversion, or implicit copy. As with `tile.sel`, `tmp` is optional and
PTODSL synthesizes any required scratch tile automatically when omitted.

---

### 8.1.9 Type conversion

#### `pto.tile.cvt(src: Tile, dst: Tile, *, rmode: RoundMode = RoundMode.NONE) -> None`

**Description**: Element-wise type conversion. The destination tile's `dtype` determines the target type. Low-precision tile conversion follows the TileOps backend support, including `f32 -> f8e4m3/f8e5m2/hif8`, `f16 -> hif8`, and `bf16 -> f4e1m2x2/f4e2m1x2`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile |
| `dst` | `Tile` | Destination tile (with target dtype) |
| `rmode` | `RoundMode` | Rounding mode: `NONE`, `RINT`, `ROUND`, `FLOOR`, `CEIL`, `TRUNC`, `ODD`, `CAST_RINT` |

**Returns**: None.

**Example**:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.tile_low_precision_cvt","symbol":"compute_ops_tile_low_precision_cvt_probe","compile":{}} -->
```python
src = pto.alloc_tile(shape=[128, 64], dtype=pto.f32)
dst = pto.alloc_tile(shape=[128, 64], dtype=pto.f8e4m3)
pto.tile.cvt(src, dst, rmode=pto.RoundMode.RINT)
```

---

### 8.1.10 Bitwise ops

Bitwise operations on integer tiles (i8, i16, i32, etc.). All follow the standard `(src, dst)` or `(src0, src1, dst)` pattern.

#### Unary bitwise

#### `pto.tile.bit_not(src: Tile, dst: Tile) -> None`

**Description**: Element-wise bitwise NOT: `dst[i,j] = ~src[i,j]`. Integer types only.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile (integer dtype) |
| `dst` | `Tile` | Destination tile |

**Returns**: None.

---

#### Binary bitwise (tile-tile)

#### `pto.tile.bit_and(src0: Tile, src1: Tile, dst: Tile) -> None`
#### `pto.tile.bit_or(src0: Tile, src1: Tile, dst: Tile) -> None`
#### `pto.tile.bit_shl(src0: Tile, src1: Tile, dst: Tile) -> None`
#### `pto.tile.bit_shr(src0: Tile, src1: Tile, dst: Tile) -> None`

**Description**: Element-wise bitwise `dst[i,j] = src0[i,j] <op> src1[i,j]`. Integer types only.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src0` | `Tile` | First source tile |
| `src1` | `Tile` | Second source tile |
| `dst` | `Tile` | Destination tile |

**Returns**: None.

---

#### `pto.tile.bit_xor(src0: Tile, src1: Tile, dst: Tile, *, tmp: Tile | None = None) -> None`

**Description**: Element-wise bitwise XOR. Requires an additional scratch buffer `tmp` of the same type as `dst`. When `tmp` is omitted, PTODSL synthesizes a matching scratch tile automatically.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src0` | `Tile` | First source tile |
| `src1` | `Tile` | Second source tile |
| `dst` | `Tile` | Destination tile |
| `tmp` | `Tile | None` | Optional scratch tile; when omitted, PTODSL synthesizes one automatically |

**Returns**: None.

---

#### Binary bitwise (tile-scalar)

#### `pto.tile.bit_ands(src: Tile, scalar: ScalarType, dst: Tile) -> None`
#### `pto.tile.bit_ors(src: Tile, scalar: ScalarType, dst: Tile) -> None`
#### `pto.tile.bit_shls(src: Tile, scalar: ScalarType, dst: Tile) -> None`
#### `pto.tile.bit_shrs(src: Tile, scalar: ScalarType, dst: Tile) -> None`

**Description**: Element-wise `dst[i,j] = src[i,j] <op> scalar`. The scalar is broadcast to all elements. Integer types only.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile |
| `scalar` | `ScalarType` | Scalar operand (Python int or PTO scalar) |
| `dst` | `Tile` | Destination tile |

**Returns**: None.

---

#### `pto.tile.bit_xors(src: Tile, scalar: ScalarType, dst: Tile, *, tmp: Tile | None = None) -> None`

**Description**: Element-wise bitwise XOR with scalar. Requires an additional scratch buffer `tmp` of the same type as `dst`. When `tmp` is omitted, PTODSL synthesizes a matching scratch tile automatically.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile |
| `scalar` | `ScalarType` | Scalar operand |
| `dst` | `Tile` | Destination tile |
| `tmp` | `Tile | None` | Optional scratch tile; when omitted, PTODSL synthesizes one automatically |

**Returns**: None.

---

### 8.1.11 Partial elementwise ops

Partial elementwise ops compute over the **intersection** of the valid regions of two source tiles. This allows element-wise arithmetic between tiles that have different `valid_shape`s — only the overlapping area is computed.

#### `pto.tile.partadd(src0: Tile, src1: Tile, dst: Tile) -> None`
#### `pto.tile.partmul(src0: Tile, src1: Tile, dst: Tile) -> None`
#### `pto.tile.partmax(src0: Tile, src1: Tile, dst: Tile) -> None`
#### `pto.tile.partmin(src0: Tile, src1: Tile, dst: Tile) -> None`

**Description**: Element-wise `dst[i,j] = src0[i,j] <op> src1[i,j]` over the intersection of `src0.valid_shape` and `src1.valid_shape`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src0` | `Tile` | First source tile (may have a partial valid region) |
| `src1` | `Tile` | Second source tile (may have a partial valid region) |
| `dst` | `Tile` | Destination tile |

**Returns**: None.

**Example** — adding tiles with different valid regions:

```python
# a_tile: valid_shape = [64, 32], b_tile: valid_shape = [64, 64]
# The partial add only operates on the intersection: 64 columns × min(32, 64) = 32 columns
pto.tile.partadd(a_tile, b_tile, result_tile)
```

---

#### `pto.tile.partargmax(src0: Tile, src1: Tile, src0_idx: Tile, src1_idx: Tile, dst: Tile, dst_idx: Tile) -> None`
#### `pto.tile.partargmin(src0: Tile, src1: Tile, src0_idx: Tile, src1_idx: Tile, dst: Tile, dst_idx: Tile) -> None`

**Description**: Partial elementwise max/min over the intersection of the two
valid regions that also propagates the winning source selector: for each
element the value tile `dst` receives the winning `src0`/`src1` element while
the index tile `dst_idx` receives the corresponding `src0_idx`/`src1_idx`
element (`ui32` tiles of the same shape as the sources).

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src0`, `src1` | `Tile` | Source tiles (may have partial valid regions) |
| `src0_idx`, `src1_idx` | `Tile` | Per-source selector tiles (`ui32`) |
| `dst` | `Tile` | Winning-value destination tile |
| `dst_idx` | `Tile` | Winning-selector destination tile (`ui32`) |

**Returns**: None.

---

### 8.1.12 Fill/padding

Fill-padding ops copy a source tile's valid region into a destination tile, filling the remaining physical elements (outside `src.valid_shape`) with a configured pad value. The pad value is specified at tile allocation time via the tile's `PadValue` attribute (`Null`, `Zero`, `Max`, or `Min`).

#### `pto.tile.fillpad(src: Tile, dst: Tile) -> None`

**Description**: Copies `src`'s valid region into `dst` and fills extra elements of `dst` with the pad value configured on `dst`'s type. The `dst` physical shape must be at least as large as `src.valid_shape`.

#### `pto.tile.fillpad_expand(src: Tile, dst: Tile) -> None`

**Description**: Like `fillpad`, but the destination tile may have a different shape in the partition/tensor view. The src valid region is copied and the expanded area is filled with the pad value. Useful when expanding a tile into a larger buffer for downstream processing.

#### `pto.tile.fillpad_inplace(src: Tile, dst: Tile) -> None`

**Description**: In-place variant of `fillpad`. `src` and `dst` may refer to the same tile buffer, padding the tile's own valid region in place.

**Parameters** (all three ops):

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile (with valid region to copy) |
| `dst` | `Tile` | Destination tile (carries `PadValue` attribute set at allocation) |

**Returns**: None.

**Example** — padding a partial tile to full shape:

```python
# tile has valid_shape [32, 16] in a physical buffer of [32, 32]
# pad=Zero at allocation time fills extra columns with zeros
pto.tile.fillpad(partial_tile, padded_tile)
```

---

### 8.1.13 Contiguous integer sequence

#### `pto.tile.ci(start: ScalarType, dst: Tile, *, tmp: Tile | None = None, descending: bool = False) -> None`

**Description**: Generates a contiguous integer sequence into a destination tile. The tile is filled with sequential integer values starting from `start`.

Conceptually:

```text
ascending:  dst[0, j] = start + j   for j in 0..cols-1
descending: dst[0, j] = start - j   for j in 0..cols-1
```

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `start` | `ScalarType` | Starting value of the sequence (must match `dst` element type) |
| `dst` | `Tile` | Destination tile (must have `valid_shape[0] == 1`, i.e., single row) |
| `tmp` | `Tile | None` | Optional scratch tile; when omitted, PTODSL uses the default backend path |
| `descending` | `bool` | If `False` (default), generate ascending sequence; if `True`, generate descending sequence |

**Returns**: None.

**Constraints**:

- `dst` must be a 1-row tile: `valid_shape[0] == 1`.
- `dst` element type must be one of: `i16`, `ui16`, `i32`, `ui32`.
- `start` must have the same element type as `dst`.
- `dst` must use row-major layout in UB memory space.

**Example** — generate ascending and descending index sequences:

```python
# Generate ascending indices: [5, 6, 7, ..., 36] (32 elements)
idx_tile = pto.alloc_tile(shape=[1, 32], dtype=pto.i32)
pto.tile.ci(5, idx_tile)

# Generate descending indices: [100, 99, 98, ..., 69] (32 elements)
desc_tile = pto.alloc_tile(shape=[1, 32], dtype=pto.i32)
pto.tile.ci(100, desc_tile, descending=True)
```

---

### 8.1.14 Tile windowing and tile-level matmul

Tile windowing and tile-level matmul cover two common patterns in tiled matrix algorithms:

- **Windowing** — `extract` and `insert` copy rectangular tile windows between buffers at explicit row/column offsets, typically used to move data between carrier tiles (MAT/VEC) and compute scratch tiles (LEFT/RIGHT/ACC).
- **Tile matmul** — `matmul` and `matmul_acc` dispatch matrix multiplication directly on LEFT, RIGHT, and ACC scratch tiles. These are the high-level counterparts to the cube-level `mad*` micro-ops in Section 8.3 — use them when you want the compiler to handle cube staging and instruction selection.

#### `pto.tile.extract(src: Tile, dst: Tile, index_row: IndexLike, index_col: IndexLike) -> None`

**Description**: Copies a tile-sized rectangular window from `src` into `dst`, starting at the logical tile offset `(index_row, index_col)` inside `src`. The window size is determined by `dst`'s shape — every element of `dst` receives the value from the corresponding position in the addressed region of `src`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile buffer |
| `dst` | `Tile` | Destination tile buffer that receives the extracted window |
| `index_row` | `IndexLike` | Row offset of the extracted window in `src` |
| `index_col` | `IndexLike` | Column offset of the extracted window in `src` |

**Returns**: None.

**Constraints**:
- `index_row` and `index_col` must be non-negative.
- `src` and `dst` must have compatible element types (checked by the PTO verifier).
- Supported source/destination memory-space and layout pairs depend on the target architecture. Common cases include MAT → LEFT/RIGHT extraction.

**Example** — extract a MAT tile window into LEFT scratch:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.tile_window_matmul","symbol":"compute_ops_tile_window_matmul_probe","compile":{"BLOCK_M":16,"BLOCK_K":16,"BLOCK_N":16,"CARRIER_M":64,"CARRIER_N":64}} -->
```python
src_mat = pto.alloc_tile(shape=[64, 64], dtype=pto.f32, memory_space=pto.MemorySpace.MAT)
lhs_l0a = pto.alloc_tile(
    shape=[16, 16],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.LEFT,
    blayout="ColMajor",
    slayout="RowMajor",
)
pto.tile.extract(src_mat, lhs_l0a, 16, 0)
```

---

#### `pto.tile.insert(src: Tile, dst: Tile, index_row: IndexLike, index_col: IndexLike) -> None`

**Description**: Writes `src` into a tile-sized rectangular window of `dst`, starting at the logical tile offset `(index_row, index_col)` inside `dst`. The window size is determined by `src`'s shape — every element of `src` is written to the corresponding position in the addressed region of `dst`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile buffer to insert |
| `dst` | `Tile` | Destination tile buffer that receives the inserted window |
| `index_row` | `IndexLike` | Row offset of the insertion point in `dst` |
| `index_col` | `IndexLike` | Column offset of the insertion point in `dst` |

**Returns**: None.

**Constraints**:
- `index_row` and `index_col` must be non-negative.
- `src` must fit within the addressed destination window: `index_row + src.rows <= dst.rows` and `index_col + src.cols <= dst.cols`.
- Supported source/destination memory-space, layout, and dtype combinations depend on the target architecture. Common cases include ACC → MAT, VEC → MAT, and VEC → VEC.

**Example** — insert an ACC tile back into a MAT carrier tile:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.tile_window_matmul","symbol":"compute_ops_tile_window_matmul_probe","compile":{"BLOCK_M":16,"BLOCK_K":16,"BLOCK_N":16,"CARRIER_M":64,"CARRIER_N":64}} -->
```python
acc_tile = pto.alloc_tile(
    shape=[16, 16],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.ACC,
    blayout="ColMajor",
    slayout="RowMajor",
)
dst_mat = pto.alloc_tile(
    shape=[64, 64],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.MAT,
    blayout="ColMajor",
    slayout="RowMajor",
)
pto.tile.insert(acc_tile, dst_mat, 0, 32)
```

---

#### `pto.tile.matmul(lhs: Tile, rhs: Tile, dst: Tile) -> None`

**Description**: Tile-level matrix multiplication. Computes the product `lhs @ rhs` on the matrix pipeline and writes the result into `dst`.

Conceptually:

```text
dst[m, n] = sum_k lhs[m, k] * rhs[k, n]
```

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `lhs` | `Tile` | Left operand tile, typically in `MemorySpace.LEFT` |
| `rhs` | `Tile` | Right operand tile, typically in `MemorySpace.RIGHT` |
| `dst` | `Tile` | Destination accumulator tile, typically in `MemorySpace.ACC` |

**Returns**: None.

**Constraints**:
- Shapes must satisfy the standard matrix multiply relationship: `lhs.rows == dst.rows`, `lhs.cols == rhs.rows`, and `rhs.cols == dst.cols`.
- Supported dtype triples depend on the target architecture. Common cases include `f16`/`bf16`/`f32` inputs with `f32` accumulation and `i8` inputs with `i32` accumulation.
- Operands should be scratch tiles allocated in LEFT, RIGHT, and ACC memory spaces respectively. Use `extract` beforehand to stage data into these scratch tiles from carrier buffers.

**Example** — compute one cube tile product:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.tile_window_matmul","symbol":"compute_ops_tile_window_matmul_probe","compile":{"BLOCK_M":16,"BLOCK_K":16,"BLOCK_N":16,"CARRIER_M":64,"CARRIER_N":64}} -->
```python
lhs_l0a = pto.alloc_tile(
    shape=[16, 16],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.LEFT,
    blayout="ColMajor",
    slayout="RowMajor",
)
rhs_l0b = pto.alloc_tile(
    shape=[16, 16],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.RIGHT,
    blayout="RowMajor",
    slayout="ColMajor",
)
acc_l0c = pto.alloc_tile(
    shape=[16, 16],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.ACC,
    blayout="ColMajor",
    slayout="RowMajor",
)
pto.tile.matmul(lhs_l0a, rhs_l0b, acc_l0c)
```

---

#### `pto.tile.matmul_acc(acc_in: Tile, lhs: Tile, rhs: Tile, dst: Tile) -> None`

**Description**: Accumulating tile-level matrix multiplication. Adds the product `lhs @ rhs` to `acc_in` and writes the accumulated result into `dst`. This is the accumulating variant of `matmul` — use it for split-K accumulation or multi-stage matmul where each K-slice product is added onto a running accumulator.

Conceptually:

```text
dst[m, n] = acc_in[m, n] + sum_k lhs[m, k] * rhs[k, n]
```

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `acc_in` | `Tile` | Existing accumulator tile used as the accumulation input |
| `lhs` | `Tile` | Left operand tile, typically in `MemorySpace.LEFT` |
| `rhs` | `Tile` | Right operand tile, typically in `MemorySpace.RIGHT` |
| `dst` | `Tile` | Destination accumulator tile |

**Returns**: None.

**Constraints**:
- `lhs`, `rhs`, and `dst` must satisfy the same shape and memory-space relationship as `pto.tile.matmul`.
- `acc_in` must be an ACC tile, typically with the same shape and dtype as `dst`.

**Example** — accumulate a second K-slice into an ACC tile:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.tile_window_matmul","symbol":"compute_ops_tile_window_matmul_probe","compile":{"BLOCK_M":16,"BLOCK_K":16,"BLOCK_N":16,"CARRIER_M":64,"CARRIER_N":64}} -->
```python
acc_prev = pto.alloc_tile(
    shape=[16, 16],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.ACC,
    blayout="ColMajor",
    slayout="RowMajor",
)
lhs_l0a = pto.alloc_tile(
    shape=[16, 16],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.LEFT,
    blayout="ColMajor",
    slayout="RowMajor",
)
rhs_l0b = pto.alloc_tile(
    shape=[16, 16],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.RIGHT,
    blayout="RowMajor",
    slayout="ColMajor",
)
acc_next = pto.alloc_tile(
    shape=[16, 16],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.ACC,
    blayout="ColMajor",
    slayout="RowMajor",
)
pto.tile.matmul_acc(acc_prev, lhs_l0a, rhs_l0b, acc_next)
```

---

#### `pto.tile.matmul_bias(lhs: Tile, rhs: Tile, bias: Tile, dst: Tile) -> None`

**Description**: Bias-enabled tile-level matrix multiplication. Computes the
product `lhs @ rhs`, adds the `bias` tile, and writes the result into `dst`.
This is the ordinary-precision counterpart of `pto.tile.matmul_mx_bias`.

```text
dst[m, n] = sum_k lhs[m, k] * rhs[k, n] + bias[n]
```

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `lhs` | `Tile` | Left operand tile, typically in `MemorySpace.LEFT` |
| `rhs` | `Tile` | Right operand tile, typically in `MemorySpace.RIGHT` |
| `bias` | `Tile` | Bias tile in `MemorySpace.BIAS`, broadcast across M |
| `dst` | `Tile` | Destination accumulator tile, typically in `MemorySpace.ACC` |

**Returns**: None.

**Constraints**:
- `lhs`, `rhs`, and `dst` must satisfy the same shape and memory-space relationship as `pto.tile.matmul`.
- `bias` must be a `[1, N]` tile in `MemorySpace.BIAS` with the same element type as `dst`.

**Example** — compute one cube tile product with a bias add:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.tile_window_matmul","symbol":"compute_ops_tile_window_matmul_probe","compile":{"BLOCK_M":16,"BLOCK_K":16,"BLOCK_N":16,"CARRIER_M":64,"CARRIER_N":64}} -->
```python
lhs_l0a = pto.alloc_tile(
    shape=[16, 16],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.LEFT,
    blayout="ColMajor",
    slayout="RowMajor",
)
rhs_l0b = pto.alloc_tile(
    shape=[16, 16],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.RIGHT,
    blayout="RowMajor",
    slayout="ColMajor",
)
bias_bt = pto.alloc_tile(
    shape=[1, 16],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.BIAS,
    valid_shape=[1, 16],
)
acc_l0c = pto.alloc_tile(
    shape=[16, 16],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.ACC,
    blayout="ColMajor",
    slayout="RowMajor",
)
pto.tile.matmul_bias(lhs_l0a, rhs_l0b, bias_bt, acc_l0c)
```

---

#### `pto.tile.matmul_mx(lhs: Tile, lhs_scale: Tile, rhs: Tile, rhs_scale: Tile, dst: Tile) -> None`

**Description**: Tile-level MX matrix multiplication. Computes the product `lhs @ rhs` on the matrix pipeline and writes the result into `dst`. This variant keeps the tile-op abstraction while making the microscaling payload explicit through `lhs_scale` and `rhs_scale`.

Conceptually:

```text
dst[m, n] = sum_k lhs[m, k] * rhs[k, n]
```

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `lhs` | `Tile` | Left operand tile, typically in `MemorySpace.LEFT` |
| `lhs_scale` | `Tile` | Left microscaling tile, typically in `MemorySpace.SCALING` |
| `rhs` | `Tile` | Right operand tile, typically in `MemorySpace.RIGHT` |
| `rhs_scale` | `Tile` | Right microscaling tile, typically in `MemorySpace.SCALING` |
| `dst` | `Tile` | Destination accumulator tile, typically in `MemorySpace.ACC` |

**Returns**: None.

**Constraints**:
- `lhs`, `rhs`, and `dst` must satisfy the same shape and memory-space relationship as `pto.tile.matmul`.
- `lhs_scale` and `rhs_scale` must be `MemorySpace.SCALING` tiles.
- On A5, `lhs` should use `blayout="ColMajor", slayout="RowMajor"`; `rhs` should use `blayout="RowMajor", slayout="ColMajor"`; `dst` should use `blayout="ColMajor", slayout="RowMajor"`.
- On A5, `lhs_scale` should use `blayout="RowMajor"`, `slayout="RowMajor"`, `fractal_size=32`; `rhs_scale` should use `blayout="ColMajor"`, `slayout="ColMajor"`, `fractal_size=32`.
- Supported operand dtype pairs include mixed low-precision MX combinations such as `f8e4m3/f8e5m2` and `f4e1m2x2/f4e2m1x2`.

**Example** — compute one MX cube tile product:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.tile_mx_compute","symbol":"compute_ops_tile_mx_compute_probe","compile":{}} -->
```python
lhs_l0a_mx = pto.alloc_tile(
    shape=[16, 64],
    dtype=pto.f8e4m3,
    memory_space=pto.MemorySpace.LEFT,
    valid_shape=[16, 64],
    blayout="ColMajor",
    slayout="RowMajor",
)
lhs_scale = pto.alloc_tile(
    shape=[16, 2],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.SCALING,
    valid_shape=[16, 2],
    blayout="RowMajor",
    slayout="RowMajor",
    fractal_size=32,
)
rhs_l0b_mx = pto.alloc_tile(
    shape=[64, 16],
    dtype=pto.f8e5m2,
    memory_space=pto.MemorySpace.RIGHT,
    valid_shape=[64, 16],
    blayout="RowMajor",
    slayout="ColMajor",
)
rhs_scale = pto.alloc_tile(
    shape=[2, 16],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.SCALING,
    valid_shape=[2, 16],
    blayout="ColMajor",
    slayout="ColMajor",
    fractal_size=32,
)
acc_l0c = pto.alloc_tile(
    shape=[16, 16],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.ACC,
    valid_shape=[16, 16],
    blayout="ColMajor",
    slayout="RowMajor",
)
pto.tile.matmul_mx(lhs_l0a_mx, lhs_scale, rhs_l0b_mx, rhs_scale, acc_l0c)
```

---

#### `pto.tile.matmul_mx_acc(acc_in: Tile, lhs: Tile, lhs_scale: Tile, rhs: Tile, rhs_scale: Tile, dst: Tile) -> None`

**Description**: Accumulating tile-level MX matrix multiplication. Adds the product `lhs @ rhs` to `acc_in` and writes the accumulated result into `dst`.

Conceptually:

```text
dst[m, n] = acc_in[m, n] + sum_k lhs[m, k] * rhs[k, n]
```

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `acc_in` | `Tile` | Existing accumulator tile used as the accumulation input |
| `lhs` | `Tile` | Left operand tile, typically in `MemorySpace.LEFT` |
| `lhs_scale` | `Tile` | Left microscaling tile, typically in `MemorySpace.SCALING` |
| `rhs` | `Tile` | Right operand tile, typically in `MemorySpace.RIGHT` |
| `rhs_scale` | `Tile` | Right microscaling tile, typically in `MemorySpace.SCALING` |
| `dst` | `Tile` | Destination accumulator tile |

**Returns**: None.

**Constraints**:
- `lhs`, `rhs`, `lhs_scale`, `rhs_scale`, and `dst` must satisfy the same constraints as `pto.tile.matmul_mx`.
- `acc_in` must be an ACC tile, typically with the same shape and dtype as `dst`.

**Example** — accumulate a second MX K-slice into an ACC tile:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.tile_mx_compute","symbol":"compute_ops_tile_mx_compute_probe","compile":{}} -->
```python
acc_prev = pto.alloc_tile(
    shape=[16, 16],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.ACC,
    valid_shape=[16, 16],
    blayout="ColMajor",
    slayout="RowMajor",
)
lhs_l0a_mx = pto.alloc_tile(
    shape=[16, 64],
    dtype=pto.f8e4m3,
    memory_space=pto.MemorySpace.LEFT,
    valid_shape=[16, 64],
    blayout="ColMajor",
    slayout="RowMajor",
)
lhs_scale = pto.alloc_tile(
    shape=[16, 2],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.SCALING,
    valid_shape=[16, 2],
    blayout="RowMajor",
    slayout="RowMajor",
    fractal_size=32,
)
rhs_l0b_mx = pto.alloc_tile(
    shape=[64, 16],
    dtype=pto.f8e5m2,
    memory_space=pto.MemorySpace.RIGHT,
    valid_shape=[64, 16],
    blayout="RowMajor",
    slayout="ColMajor",
)
rhs_scale = pto.alloc_tile(
    shape=[2, 16],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.SCALING,
    valid_shape=[2, 16],
    blayout="ColMajor",
    slayout="ColMajor",
    fractal_size=32,
)
acc_next = pto.alloc_tile(
    shape=[16, 16],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.ACC,
    valid_shape=[16, 16],
    blayout="ColMajor",
    slayout="RowMajor",
)
pto.tile.matmul_mx_acc(acc_prev, lhs_l0a_mx, lhs_scale, rhs_l0b_mx, rhs_scale, acc_next)
```

---

#### `pto.tile.matmul_mx_bias(lhs: Tile, lhs_scale: Tile, rhs: Tile, rhs_scale: Tile, bias: Tile, dst: Tile) -> None`

**Description**: Bias-enabled tile-level MX matrix multiplication. Computes the MX product `lhs @ rhs`, adds the bias input carried by `bias`, and writes the result into `dst`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `lhs` | `Tile` | Left operand tile, typically in `MemorySpace.LEFT` |
| `lhs_scale` | `Tile` | Left microscaling tile, typically in `MemorySpace.SCALING` |
| `rhs` | `Tile` | Right operand tile, typically in `MemorySpace.RIGHT` |
| `rhs_scale` | `Tile` | Right microscaling tile, typically in `MemorySpace.SCALING` |
| `bias` | `Tile` | Bias tile, typically in `MemorySpace.BIAS` |
| `dst` | `Tile` | Destination accumulator tile |

**Returns**: None.

**Constraints**:
- `lhs`, `rhs`, `lhs_scale`, `rhs_scale`, and `dst` must satisfy the same constraints as `pto.tile.matmul_mx`.
- `bias` must satisfy the target architecture's cube bias layout and shape requirements. A common A5 case is a `[1, N]` tile in `MemorySpace.BIAS`.

**Example** — add a bias tile on the MX cube path:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.tile_mx_compute","symbol":"compute_ops_tile_mx_compute_probe","compile":{}} -->
```python
lhs_l0a_mx = pto.alloc_tile(
    shape=[16, 64],
    dtype=pto.f8e4m3,
    memory_space=pto.MemorySpace.LEFT,
    valid_shape=[16, 64],
    blayout="ColMajor",
    slayout="RowMajor",
)
lhs_scale = pto.alloc_tile(
    shape=[16, 2],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.SCALING,
    valid_shape=[16, 2],
    blayout="RowMajor",
    slayout="RowMajor",
    fractal_size=32,
)
rhs_l0b_mx = pto.alloc_tile(
    shape=[64, 16],
    dtype=pto.f8e5m2,
    memory_space=pto.MemorySpace.RIGHT,
    valid_shape=[64, 16],
    blayout="RowMajor",
    slayout="ColMajor",
)
rhs_scale = pto.alloc_tile(
    shape=[2, 16],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.SCALING,
    valid_shape=[2, 16],
    blayout="ColMajor",
    slayout="ColMajor",
    fractal_size=32,
)
bias_tile = pto.alloc_tile(
    shape=[1, 16],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.BIAS,
    valid_shape=[1, 16],
)
acc_l0c = pto.alloc_tile(
    shape=[16, 16],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.ACC,
    valid_shape=[16, 16],
    blayout="ColMajor",
    slayout="RowMajor",
)
pto.tile.matmul_mx_bias(lhs_l0a_mx, lhs_scale, rhs_l0b_mx, rhs_scale, bias_tile, acc_l0c)
```

---

#### `pto.tile.gemv(lhs: Tile, rhs: Tile, dst: Tile) -> None`

**Description**: Tile-level ordinary GEMV. Computes `lhs @ rhs` on the cube
pipeline and writes the result into `dst`. The usual A5 shape is a single
logical row in `lhs` and `dst`.

Conceptually:

```text
dst[m, n] = sum_k lhs[m, k] * rhs[k, n]
```

The operands must be staged in compatible `LEFT`, `RIGHT`, and `ACC` tiles.
This operation is the ordinary-precision counterpart of `pto.tile.gemv_mx`.

#### `pto.tile.gemv_acc(acc_in: Tile, lhs: Tile, rhs: Tile, dst: Tile) -> None`

**Description**: Accumulating ordinary GEMV. Adds `lhs @ rhs` to `acc_in` and
writes the result into `dst`; use it for split-K GEMV.

```text
dst[m, n] = acc_in[m, n] + sum_k lhs[m, k] * rhs[k, n]
```

`acc_in` and `dst` must be compatible `ACC` tiles, while `lhs` and `rhs` must
be compatible `LEFT` and `RIGHT` tiles.

#### `pto.tile.gemv_bias(lhs: Tile, rhs: Tile, bias: Tile, dst: Tile) -> None`

**Description**: Bias-enabled ordinary GEMV. Computes `lhs @ rhs`, adds the
`bias` tile, and writes the result into `dst`.

```text
dst[m, n] = sum_k lhs[m, k] * rhs[k, n] + bias[m, n]
```

On A5, `bias` is normally a `[1, N]` tile in `MemorySpace.BIAS`, and `dst` is
an `ACC` tile.

#### `pto.tile.gemv_mx(lhs: Tile, lhs_scale: Tile, rhs: Tile, rhs_scale: Tile, dst: Tile) -> None`

**Description**: Tile-level MX GEMV. Computes the product `lhs @ rhs` on the matrix pipeline and writes the result into `dst`. This surface lowers to `pto.tgemv.mx` and is the tile-level counterpart to MX GEMV execution.

Conceptually:

```text
dst[m, n] = sum_k lhs[m, k] * rhs[k, n]
```

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `lhs` | `Tile` | Left operand tile, typically in `MemorySpace.LEFT` |
| `lhs_scale` | `Tile` | Left microscaling tile, typically in `MemorySpace.SCALING` |
| `rhs` | `Tile` | Right operand tile, typically in `MemorySpace.RIGHT` |
| `rhs_scale` | `Tile` | Right microscaling tile, typically in `MemorySpace.SCALING` |
| `dst` | `Tile` | Destination accumulator tile, typically in `MemorySpace.ACC` |

**Returns**: None.

**Constraints**:
- `lhs_scale` and `rhs_scale` follow the same A5 layout and `fractal_size=32` requirements as `pto.tile.matmul_mx`.
- On A5, GEMV commonly uses a single logical row on the left-hand side and destination tile.
- Prefer this dedicated GEMV surface instead of relying on `mad_mx(..., disable_gemv=False)` when you are staying in tile world.

**Example** — compute one MX GEMV tile product:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.tile_mx_compute","symbol":"compute_ops_tile_mx_compute_probe","compile":{}} -->
```python
lhs_l0a_mx = pto.alloc_tile(
    shape=[1, 64],
    dtype=pto.f8e4m3,
    memory_space=pto.MemorySpace.LEFT,
    valid_shape=[1, 64],
    blayout="ColMajor",
    slayout="RowMajor",
)
lhs_scale = pto.alloc_tile(
    shape=[1, 2],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.SCALING,
    valid_shape=[1, 2],
    blayout="RowMajor",
    slayout="RowMajor",
    fractal_size=32,
)
rhs_l0b_mx = pto.alloc_tile(
    shape=[64, 16],
    dtype=pto.f8e5m2,
    memory_space=pto.MemorySpace.RIGHT,
    valid_shape=[64, 16],
    blayout="RowMajor",
    slayout="ColMajor",
)
rhs_scale = pto.alloc_tile(
    shape=[2, 16],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.SCALING,
    valid_shape=[2, 16],
    blayout="ColMajor",
    slayout="ColMajor",
    fractal_size=32,
)
acc_l0c = pto.alloc_tile(
    shape=[1, 16],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.ACC,
    valid_shape=[1, 16],
    blayout="ColMajor",
    slayout="RowMajor",
)
pto.tile.gemv_mx(lhs_l0a_mx, lhs_scale, rhs_l0b_mx, rhs_scale, acc_l0c)
```

---

#### `pto.tile.gemv_mx_acc(acc_in: Tile, lhs: Tile, lhs_scale: Tile, rhs: Tile, rhs_scale: Tile, dst: Tile) -> None`

**Description**: Accumulating tile-level MX GEMV. Adds the product `lhs @ rhs` to `acc_in` and writes the accumulated result into `dst`.

Conceptually:

```text
dst[m, n] = acc_in[m, n] + sum_k lhs[m, k] * rhs[k, n]
```

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `acc_in` | `Tile` | Existing accumulator tile used as the accumulation input |
| `lhs` | `Tile` | Left operand tile, typically in `MemorySpace.LEFT` |
| `lhs_scale` | `Tile` | Left microscaling tile, typically in `MemorySpace.SCALING` |
| `rhs` | `Tile` | Right operand tile, typically in `MemorySpace.RIGHT` |
| `rhs_scale` | `Tile` | Right microscaling tile, typically in `MemorySpace.SCALING` |
| `dst` | `Tile` | Destination accumulator tile |

**Returns**: None.

**Constraints**:
- `lhs`, `rhs`, `lhs_scale`, `rhs_scale`, and `dst` must satisfy the same constraints as `pto.tile.gemv_mx`.
- `acc_in` must be an ACC tile, typically with the same shape and dtype as `dst`.

**Example** — accumulate a second MX GEMV K-slice into an ACC tile:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.tile_mx_compute","symbol":"compute_ops_tile_mx_compute_probe","compile":{}} -->
```python
acc_prev = pto.alloc_tile(
    shape=[1, 16],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.ACC,
    valid_shape=[1, 16],
    blayout="ColMajor",
    slayout="RowMajor",
)
lhs_l0a_mx = pto.alloc_tile(
    shape=[1, 64],
    dtype=pto.f8e4m3,
    memory_space=pto.MemorySpace.LEFT,
    valid_shape=[1, 64],
    blayout="ColMajor",
    slayout="RowMajor",
)
lhs_scale = pto.alloc_tile(
    shape=[1, 2],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.SCALING,
    valid_shape=[1, 2],
    blayout="RowMajor",
    slayout="RowMajor",
    fractal_size=32,
)
rhs_l0b_mx = pto.alloc_tile(
    shape=[64, 16],
    dtype=pto.f8e5m2,
    memory_space=pto.MemorySpace.RIGHT,
    valid_shape=[64, 16],
    blayout="RowMajor",
    slayout="ColMajor",
)
rhs_scale = pto.alloc_tile(
    shape=[2, 16],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.SCALING,
    valid_shape=[2, 16],
    blayout="ColMajor",
    slayout="ColMajor",
    fractal_size=32,
)
acc_next = pto.alloc_tile(
    shape=[1, 16],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.ACC,
    valid_shape=[1, 16],
    blayout="ColMajor",
    slayout="RowMajor",
)
pto.tile.gemv_mx_acc(acc_prev, lhs_l0a_mx, lhs_scale, rhs_l0b_mx, rhs_scale, acc_next)
```

---

#### `pto.tile.gemv_mx_bias(lhs: Tile, lhs_scale: Tile, rhs: Tile, rhs_scale: Tile, bias: Tile, dst: Tile) -> None`

**Description**: Bias-enabled tile-level MX GEMV. Computes the MX product `lhs @ rhs`, adds the bias input carried by `bias`, and writes the result into `dst`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `lhs` | `Tile` | Left operand tile, typically in `MemorySpace.LEFT` |
| `lhs_scale` | `Tile` | Left microscaling tile, typically in `MemorySpace.SCALING` |
| `rhs` | `Tile` | Right operand tile, typically in `MemorySpace.RIGHT` |
| `rhs_scale` | `Tile` | Right microscaling tile, typically in `MemorySpace.SCALING` |
| `bias` | `Tile` | Bias tile, typically in `MemorySpace.BIAS` |
| `dst` | `Tile` | Destination accumulator tile |

**Returns**: None.

**Constraints**:
- `lhs`, `rhs`, `lhs_scale`, `rhs_scale`, and `dst` must satisfy the same constraints as `pto.tile.gemv_mx`.
- `bias` must satisfy the target architecture's cube bias layout and shape requirements. A common A5 case is a `[1, N]` tile in `MemorySpace.BIAS`.

**Example** — add a bias tile on the MX GEMV path:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.tile_mx_compute","symbol":"compute_ops_tile_mx_compute_probe","compile":{}} -->
```python
lhs_l0a_mx = pto.alloc_tile(
    shape=[1, 64],
    dtype=pto.f8e4m3,
    memory_space=pto.MemorySpace.LEFT,
    valid_shape=[1, 64],
    blayout="ColMajor",
    slayout="RowMajor",
)
lhs_scale = pto.alloc_tile(
    shape=[1, 2],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.SCALING,
    valid_shape=[1, 2],
    blayout="RowMajor",
    slayout="RowMajor",
    fractal_size=32,
)
rhs_l0b_mx = pto.alloc_tile(
    shape=[64, 16],
    dtype=pto.f8e5m2,
    memory_space=pto.MemorySpace.RIGHT,
    valid_shape=[64, 16],
    blayout="RowMajor",
    slayout="ColMajor",
)
rhs_scale = pto.alloc_tile(
    shape=[2, 16],
    dtype=pto.f16,
    memory_space=pto.MemorySpace.SCALING,
    valid_shape=[2, 16],
    blayout="ColMajor",
    slayout="ColMajor",
    fractal_size=32,
)
bias_tile = pto.alloc_tile(
    shape=[1, 16],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.BIAS,
    valid_shape=[1, 16],
)
acc_l0c = pto.alloc_tile(
    shape=[1, 16],
    dtype=pto.f32,
    memory_space=pto.MemorySpace.ACC,
    valid_shape=[1, 16],
    blayout="ColMajor",
    slayout="RowMajor",
)
pto.tile.gemv_mx_bias(lhs_l0a_mx, lhs_scale, rhs_l0b_mx, rhs_scale, bias_tile, acc_l0c)
```

---

### 8.1.15 Triangular mask generation

#### `pto.tile.tri(diagonal: IndexLike, dst: Tile, *, upper_or_lower: str | int = "lower") -> None`

**Description**: Fills `dst` with a triangular mask pattern. When `upper_or_lower="lower"` (default), `dst[i,j] = 1` if `j <= i + diagonal`, else `0`. When `upper_or_lower="upper"`, `dst[i,j] = 1` if `j >= i + diagonal`, else `0`. The `diagonal` parameter shifts the diagonal boundary and may be negative.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `diagonal` | `IndexLike` | Diagonal offset (runtime integer; may be negative) |
| `dst` | `Tile` | Destination tile (filled in-place) |
| `upper_or_lower` | `str \| int` | `"lower"` (default, equivalent to `0`) or `"upper"` (equivalent to `1`). |

> **Backward compatibility**: The DSL layer also accepts the legacy integer values `0` (`"lower"`) and `1` (`"upper"`). The internal IR uses `0`/`1` regardless of which form is passed at the DSL level.

**Returns**: None (writes to `dst`).

**Constraints**:
- `upper_or_lower` must be `"lower"` or `"upper"` (or `0`/`1`).
- `dst` must be in UB (`vec` address space) with `RowMajor` + `NoneBox` layout.
- Supported element types: `f16`, `f32`, `bf16`, `i8`, `i16`, `i32`, `ui8`, `ui16`, `ui32`.
- Runs on `PIPE_V` (vector pipe).

**Example** — lower-triangular mask with diagonal offset:

```python
# 4×8 tile, valid region 4×4
out_tile = pto.alloc_tile(shape=[4, 8], dtype=pto.f32, valid_shape=[4, 4])

# Lower triangular, diagonal=0 → dst[i,j]=1 where j<=i
pto.tile.tri(0, out_tile, upper_or_lower="lower")

# Upper triangular, diagonal=2 → dst[i,j]=1 where j>=i+2
pto.tile.tri(2, out_tile, upper_or_lower="upper")

# Lower triangular, diagonal=-1 → skips first row (i=0 has no j<=-1)
pto.tile.tri(-1, out_tile, upper_or_lower="lower")
```

---

### 8.1.16 Row-wise histogram

#### `pto.tile.histogram(src: Tile, idx: Tile, dst: Tile, *, byte: int | None = None) -> None`

**Description**: Computes a per-row ascending cumulative 256-bin histogram and writes the result to `dst`. Each row of `src` is treated as a collection of multi-byte elements; one byte plane (selected by `byte`) is histogrammed, optionally filtered by index values from `idx`. The output `dst` has shape `(rows, 256)` with `ui32` element type, where each row stores the cumulative histogram of the selected byte plane.

The `byte` parameter selects which byte of each source element to histogram, following MSB-first radix-sort ordering:

**uint16 source** (`byte` ∈ {0, 1}):

| `byte` | Byte selected | Filtering |
|--------|---------------|-----------|
| `1` (default) | MSB (bits 15–8) | None |
| `0` | LSB (bits 7–0) | Only elements whose MSB equals `idx[row]` |

**uint32 source** (`byte` ∈ {0, 1, 2, 3}):

| `byte` | Byte selected | Filtering |
|--------|---------------|-----------|
| `3` | byte3 (bits 31–24, MSB) | None |
| `2` | byte2 (bits 23–16) | byte3 == `idx[0]` |
| `1` | byte1 (bits 15–8) | byte3 == `idx[0]` AND byte2 == `idx[1]` |
| `0` | byte0 (bits 7–0, LSB) | byte3 == `idx[0]` AND byte2 == `idx[1]` AND byte1 == `idx[2]` |

The `idx` tile stores filter byte values. For uint16 sources, `idx` has shape `(rows, 1)` with `ColMajor` layout (one filter byte per row). For uint32 sources, `idx` has shape `(3-byte, cols)` with `RowMajor` layout — each row broadcasts one filter byte across all columns. When `byte=3` (uint32 MSB, no filtering), `idx` is unused.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile; element type `ui16` or `ui32`, `RowMajor` + `NoneBox` |
| `idx` | `Tile` | Filter-index tile; element type `ui8`. Layout depends on source type (see above) |
| `dst` | `Tile` | Destination tile; element type `ui32`, shape `(rows, 256)`, `RowMajor` + `NoneBox` |
| `byte` | `int \| None` | Byte selector (0–3). Default is `1`. For uint16, only 0 or 1 are valid. |

**Returns**: None (writes to `dst`).

**Constraints**:
- A5 target only.
- `src` element type must be `ui16` or `ui32`; `idx` must be `ui8`; `dst` must be `ui32`.
- `src`, `idx`, `dst` must be in UB (`vec` address space).
- `dst` rows must match `src` rows (both physical and valid).
- `dst` must have at least 256 physical columns.
- For uint16: `byte` ∈ {0, 1}; `idx` uses `ColMajor` + `NoneBox` with exactly 1 column; `idx` rows must match `src` rows.
- For uint32 with `byte` < 3: `idx` uses `RowMajor` + `NoneBox`; `idx` columns must match `src` columns; `idx` rows must equal `3 - byte`.
- For uint32 with `byte` = 3: `idx` is unused (any shape accepted).
- Runs on `PIPE_V` (vector pipe).

**Example** — uint16 MSB histogram (no filtering):

```python
# Source: 2 rows × 128 cols of uint16
src_tile = pto.alloc_tile(shape=[32, 128], dtype=pto.ui16, valid_shape=[2, 128])
# idx: 32×1 uint8 (ColMajor, unused for byte=1 but must be present)
idx_tile = pto.alloc_tile(shape=[32, 1], dtype=pto.ui8,
                           valid_shape=[2, 1], blayout="ColMajor")
# Output: 2 rows × 256 bins of uint32
dst_tile = pto.alloc_tile(shape=[32, 256], dtype=pto.ui32, valid_shape=[2, 256])

pto.tile.load(src_view, src_tile)
pto.tile.histogram(src_tile, idx_tile, dst_tile, byte=1)
pto.tile.store(dst_tile, out_view)
```

**Example** — uint32 byte3 (MSB) histogram:

```python
src_tile = pto.alloc_tile(shape=[32, 128], dtype=pto.ui32, valid_shape=[2, 128])
# idx unused for byte=3; allocate a minimal tile
idx_tile = pto.alloc_tile(shape=[1, 32], dtype=pto.ui8, valid_shape=[1, 1])
dst_tile = pto.alloc_tile(shape=[32, 256], dtype=pto.ui32, valid_shape=[2, 256])

pto.tile.load(src_view, src_tile)
pto.tile.histogram(src_tile, idx_tile, dst_tile, byte=3)
pto.tile.store(dst_tile, out_view)
```

**Example** — uint32 byte0 (LSB) histogram with full cascaded filtering:

```python
# Source: 2 rows × 128 cols of uint32
src_tile = pto.alloc_tile(shape=[32, 128], dtype=pto.ui32, valid_shape=[2, 128])
# idx: 3 rows × 128 cols of uint8 (3 filter bytes for byte=0)
idx_tile = pto.alloc_tile(shape=[3, 128], dtype=pto.ui8, valid_shape=[3, 128])
dst_tile = pto.alloc_tile(shape=[32, 256], dtype=pto.ui32, valid_shape=[2, 256])

pto.tile.load(src_view, src_tile)
pto.tile.load(idx_view, idx_tile)
pto.tile.histogram(src_tile, idx_tile, dst_tile, byte=0)
pto.tile.store(dst_tile, out_view)
```

---

### 8.1.17 Tile compute quick reference

| Category | Operations |
|----------|------------|
| Binary tile-tile | `tile.add`, `tile.sub`, `tile.mul`, `tile.div`, `tile.max`, `tile.min`, `tile.addrelu` |
| Ternary & fused arith | `tile.addc`, `tile.subc`, `tile.addsc`, `tile.subsc`, `tile.axpy` |
| Tile-scalar | `tile.adds`, `tile.subs`, `tile.muls`, `tile.divs`, `tile.maxs`, `tile.mins` |
| Unary math | `tile.exp`, `tile.log`, `tile.sqrt`, `tile.rsqrt`, `tile.recip`, `tile.pow`, `tile.pows`, `tile.abs`, `tile.neg` |
| Activation | `tile.relu`, `tile.lrelu` |
| Row reductions | `tile.rowsum`, `tile.rowmax`, `tile.rowmin`, `tile.rowprod`, `tile.rowargmax`, `tile.rowargmin` |
| Column reductions | `tile.colsum`, `tile.colmax`, `tile.colmin`, `tile.colprod` |
| Sort/gather/scatter | `tile.sort32`, `tile.mrgsort`, `tile.gather`, `tile.scatter`, `tile.mgather`, `tile.mscatter` |
| Broadcast | `tile.expands`, `tile.rowexpand`, `tile.colexpand` |
| Row-expand arith | `tile.rowexpandadd`, `tile.rowexpandsub`, `tile.rowexpandmul`, `tile.rowexpanddiv`, `tile.rowexpandmax`, `tile.rowexpandmin`, `tile.rowexpandexpdif` |
| Col-expand arith | `tile.colexpandadd`, `tile.colexpandsub`, `tile.colexpandmul`, `tile.colexpanddiv`, `tile.colexpandmax`, `tile.colexpandmin`, `tile.colexpandexpdif` |
| Selection | `tile.sel`, `tile.sels`, `tile.partsel` |
| Type conversion | `tile.cvt` |
| Bitwise | `tile.bit_not`, `tile.bit_and`, `tile.bit_or`, `tile.bit_xor`, `tile.bit_shl`, `tile.bit_shr`, `tile.bit_ands`, `tile.bit_ors`, `tile.bit_xors`, `tile.bit_shls`, `tile.bit_shrs` |
| Partial elementwise | `tile.partadd`, `tile.partmul`, `tile.partmax`, `tile.partmin`, `tile.partargmax`, `tile.partargmin` |
| Fill/padding | `tile.fillpad`, `tile.fillpad_expand`, `tile.fillpad_inplace` |
| Triangular mask | `tile.tri` |
| Row-wise histogram | `tile.histogram` |
| Contiguous integer sequence | `tile.ci` |
| Interleave / indexed concat | `tile.interleave`, `tile.deinterleave`, `tile.concatidx` |
| Windowing | `tile.extract`, `tile.insert` |
| Tile movement | `tile.mov`, `tile.concat`, `tile.prefetch` |
| Dequantize | `tile.dequant` |
| Quantize | `tile.quant`, `tile.quant_mx` |
| Synchronization | `tile.sync` |
| Debug print | `tile.print` |
| Tile matmul | `tile.matmul`, `tile.matmul_acc`, `tile.matmul_mx`, `tile.matmul_mx_acc`, `tile.matmul_mx_bias` |
| Tile gemv | `tile.gemv_mx`, `tile.gemv_mx_acc`, `tile.gemv_mx_bias` |

**Exposure boundary (ConvTile / fixpipe configuration ops)**: the PTO IR
conv-subface configuration ops — `pto.timg2col`, `pto.set_img2col_rpt`,
`pto.set_img2col_padding`, `pto.set_fmatrix`, `pto.set_quant_scalar`, and
`pto.set_quant_vector` — are defined at the IR layer but have **no PTODSL
binding**: building them requires the `conv_tile_buf` / conv-layout type
system, which PTODSL does not expose yet. These ops are therefore out of scope
for `pto.tile.*` until that subsystem lands; IR-level testing can still reach
them through the python binding (`ptoas.mlir.dialects.pto`) directly.

---

### 8.1.18 Dequantize

#### `pto.tile.dequant(src: Tile, scale: Tile, offset: Tile, dst: Tile) -> None`

**Description**: Per-row dequantize: `dst[r, c] = (float(src[r, c]) - offset[r, 0]) * scale[r, 0]`.
`src` is an integer tile (`i8` or `i16`); `scale`, `offset`, and `dst` are `f32`.
`scale` and `offset` are per-row coefficient tiles (`[rows, 1]`) broadcast across the
columns of `src`; `dst` has the same shape as `src`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Integer source tile (`i8` or `i16`), `[rows, cols]` |
| `scale` | `Tile` | Per-row f32 scale tile (`[rows, 1]`), broadcast across columns |
| `offset` | `Tile` | Per-row f32 offset tile (`[rows, 1]`), broadcast across columns |
| `dst` | `Tile` | f32 destination tile, same shape as `src` |

**Returns**: None (side-effect: writes `dst`).

**Hardware mapping**: Vector pipeline (`PIPE_V`). Source elements are converted to f32
(`i16` via an even-part convert; `i8` via a sign-extending int8→int32→f32 sequence),
then the broadcast offset is subtracted and the broadcast scale multiplied per vector chunk.

**Constraints**:

- `src` must be `i8` or `i16`; `scale`, `offset`, and `dst` must be `f32`.
- `scale` and `offset` are per-row vectors (`[rows, 1]`); `scale.valid_rows == offset.valid_rows == dst.valid_rows`.
- `dst.valid_shape == src.valid_shape`; all operands are row-major vector tiles (`loc=vec`).

**Example**:

```python
# src: i16 [rows, cols]; scale/offset: f32 [rows, 1]; dst: f32 [rows, cols]
pto.tile.dequant(src_tile, scale_tile, offset_tile, dst_tile)
```

---

#### `pto.tile.quant(src: Tile, fp: Tile, dst: Tile, quant_type: str, *, offset: Tile | None = None, tmp: Tile | None = None) -> None`

**Description**: Quantizes `f32` source tile elements into a lower-precision
integer format using the scaling parameters held in the `fp` tile
(`[rows, 1]`, column-major). `quant_type` selects the mode:

- `"INT8_SYM"`: symmetric quantization; `dst` element type must be `i8`; no
  `offset` operand is allowed.
- `"INT8_ASYM"`: asymmetric quantization; `dst` element type must be `ui8`;
  the `offset` tile is required.

`tmp` is the optional scratch tile used by the A2/A3 row-wise broadcast
lowering; on A5 it is accepted as a placeholder.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | f32 source tile |
| `fp` | `Tile` | Scaling tile (`[rows, 1]`, column-major) |
| `dst` | `Tile` | Quantized destination tile (`i8` / `ui8`) |
| `quant_type` | `str` | `"INT8_SYM"` or `"INT8_ASYM"` |
| `offset` | `Tile \| None` | Offset tile, required for `INT8_ASYM` |
| `tmp` | `Tile \| None` | Optional scratch tile |

**Returns**: None.

---

#### `pto.tile.quant_mx(src: Tile, dst: Tile, exp: Tile, max_tile: Tile, scaling: Tile, quant_type: str, *, exp_zz: Tile | None = None, scale_alg: str | None = None, store_mode: str | None = None, group_axis: str | None = None, interleave: bool | None = None) -> None`

**Description**: A5-only MX quantization. Groups `src` values along axis 0 or
axis 1, quantizes them to MXFP8 or packed MXFP4 E2M1, and materializes the
shared exponent (`exp`), per-group maximum, and reciprocal scaling
(`scaling`) outputs. `quant_type` selects `"MXFP8"` or `"MXFP4_E2M1"`.  The
per-group maximum parameter is spelled `max_tile` (the IR operand `max` is
shadowed in Python to keep the built-in `max` visible); pass it positionally
or as `max_tile=`.

Optional controls: `scale_alg` (`"OCP"` default / `"NV"`), `store_mode`
(`"nd"` / `"nz"`), `group_axis` (`"axis0"` / `"axis1"`, default groups along
axis 1), and `interleave`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile |
| `dst` | `Tile` | Quantized destination tile |
| `exp` | `Tile` | Shared-exponent output tile (`ui8`) |
| `max_tile` | `Tile` | Per-group maximum output tile (IR operand `max`) |
| `scaling` | `Tile` | Reciprocal scaling output tile |
| `quant_type` | `str` | `"MXFP8"` or `"MXFP4_E2M1"` |
| `exp_zz` | `Tile \| None` | Optional exponent-layout conversion output |
| `scale_alg` | `str \| None` | `"OCP"` or `"NV"` |
| `store_mode` | `str \| None` | `"nd"` or `"nz"` |
| `group_axis` | `str \| None` | `"axis0"` or `"axis1"` |
| `interleave` | `bool \| None` | Interleave control |

**Returns**: None.

---

### 8.1.19 Tile synchronization

#### `pto.tile.sync(*events: Tile) -> None`

**Description**: `pto.tsync ins(events...)` – direct TSYNC mapping. A thin
bridge for explicit synchronization over the given tile operands; lowers to a
`TSYNC(...)` intrinsic call with the same operand list. Unlike other tile ops
it has no DPS destination — pass at least one tile whose producers the
consumer pipe must wait for.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `*events` | `Tile` | One or more tiles to synchronize on (at least one is required) |

**Returns**: None.

```python
pto.tile.sync(ev_tile)
pto.tile.sync(ev_tile, ev_tile2)
```

---

### 8.1.20 Debug Print

#### `pto.tile.print(src: Tile, tmp: PartitionTensorView | None = None, *, print_format: str | None = None) -> None`

**Description**: Print tile contents from device code for debugging. This maps to `pto.tprint`
and has no tensor result; its observable behavior is device stdout output. `tprint`
is currently supported only by the EmitC backend.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source tile to print |
| `tmp` | `PartitionTensorView`, optional | Scratch GM view for ISA overload compatibility |
| `print_format` | `str`, optional | `width8_precision4` (default), `width8_precision2`, or `width10_precision6` |

**Constraints**:

- A5 TileLib currently supports `loc=vec` row-major tiles with `none_box` storage layout.
- Supported element types: `f16`, `f32`, `i8`, `i16`, `i32`, `ui8`, `ui16`, `ui32`.
- `tmp`, when supplied, must match the source tile shape and dtype.
- `tprint` is not supported by the VPTO backend; use `@pto.jit(..., backend="emitc")`.

**Example**:

```python
pto.tile.print(src_tile)
pto.tile.print(src_tile, print_format="width10_precision6")
```

### `pto.tile.dump(src, dst)`

**Description**: Persistent tensor dump for post-mortem inspection. Writes the
tile contents to the host-passed GM view `dst` as a 64-byte little-endian
metadata header (magic `"PTD0"`, version, element size/type, ndim, shape,
valid_shape, data offset) followed by the tile valid region in row-major order.
This maps to `pto.tdump`. Unlike `pto.tile.print`, it writes binary data to GM
rather than text output and does not abort execution. After normal kernel
completion and the necessary synchronization, the host can read the buffer.
Static valid dimensions are self-describing; actual dynamic valid extents
must be provided separately to the host decoder. `tdump` is currently
supported only by the VPTO backend.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `Tile` | Source UB tile (loc=vec) to dump |
| `dst` | `PartitionTensorView` | GM destination; header is written at the view base |

**Constraints**:

- Source and destination element types must have the same bitwidth; the
  payload preserves raw tile bits without numeric conversion.
- The source tile must have a static positive 2-D full shape whose dimensions
  fit in the 32-bit header. The valid shape must also be 2-D; dynamic valid
  dimensions are encoded as `0xFFFFFFFF` in the header, and the caller must
  ensure destination sizes equal the runtime valid dimensions. The sentinel
  means unknown, not an actual extent; full tile shape cannot replace the
  runtime valid shape when decoding the payload.
- v1 supports `loc=vec` tiles with dumpable element types
  (`f16`, `bf16`, `f32`, `i8`, `i16`, `i32`, `i64`).
- `dst` must have one dimension per tile valid dimension, with the same static
  extents: a same-element-count reshape (`64x1` for a `4x16` valid region) is
  rejected.
- Each destination dimension must be both static or both dynamic with the
  matching tile valid dimension. Padded destination rows are unsupported: the
  destination row stride must equal its row width, in elements; a dynamic
  stride and width must be provably equal. Static valid dimensions require
  matching constant destination size operands. Any extra leading normalized
  destination dimensions must have constant size operands equal to 1.
- The destination address must be 4-byte aligned, because the header is written
  with 32-bit stores. Dynamic offsets are accepted only when their strides
  preserve this alignment; the caller must ensure the buffer base is aligned.
- The backing buffer must reserve space for the 64-byte header plus the
  complete payload beyond the destination view base.
- The destination buffer must be unique per block. Every block executing the dump
  writes the same header and payload (last-writer-wins), so a multi-block kernel
  must derive the destination from the block id instead of sharing one buffer.
  Each block's reserved region must include both the 64-byte header and its
  complete payload.
- The caller allocates the buffer and transfers its contents to the host;
  `tdump` does not allocate storage, copy to host memory, or save a file.
- A complete or host-readable dump is not guaranteed after `pto.assert_`
  fails, `pto.trap()` executes, or the kernel otherwise terminates abnormally.
- `tdump` is not supported by the EmitC backend; use `@pto.jit(..., backend="vpto")`.

**Example**:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.tdump","symbol":"compute_ops_tdump_probe","compile":{}} -->
```python
view = pto.make_tensor_view(out, shape=[8, 16], strides=[16, 1])
part = pto.partition_view(view, offsets=[0, 0], sizes=[8, 16])
tile = pto.alloc_tile(shape=[8, 16], dtype=pto.f32)
pto.tile.dump(tile, part)
```

---

## 8.2 Vector compute (L3 — `@pto.tileop`)

Vector compute ops operate on `VRegType` values inside `@pto.tileop` sub-kernels. Every vector op takes a `MaskType` predicate that gates which lanes participate; masked-off lanes produce an unspecified result (use the result only where the mask is true, or feed it to a masked store).

All vector ops in this section follow the pattern established in Section 7.3 for tile-index and pointer-form addressing. The signatures below use the vector-register form — tile-index forms load into `vreg` first, then compute.

Unless a section explicitly says otherwise, the generic vector compute ops below expect compute-capable vector element types. Low-precision `vreg` payloads are intended for explicit memory/conversion paths such as `vlds`, `vsts`, `vcvt`, `vmulscvt`, and `vpack`; convert them to `f16`, `bf16`, `f32`, or another supported compute type before using generic vector arithmetic, reduction, or select ops.

### 8.2.1 Unary vector ops

#### `pto.vexp(vec: VRegType, mask: MaskType) -> VRegType`
#### `pto.vln(vec: VRegType, mask: MaskType) -> VRegType`
#### `pto.vsqrt(vec: VRegType, mask: MaskType) -> VRegType`
#### `pto.vabs(vec: VRegType, mask: MaskType) -> VRegType`
#### `pto.vneg(vec: VRegType, mask: MaskType) -> VRegType`
#### `pto.vrec(vec: VRegType, mask: MaskType) -> VRegType`
#### `pto.vrsqrt(vec: VRegType, mask: MaskType) -> VRegType`
#### `pto.vrelu(vec: VRegType, mask: MaskType) -> VRegType`
#### `pto.vnot(vec: VRegType, mask: MaskType) -> VRegType`

**Description**: Element-wise unary operation under mask. `vrec` = reciprocal, `vrsqrt` = inverse square root, `vrelu` = `max(0, x)`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `vec` | `VRegType` | Input vector |
| `mask` | `MaskType` | Predicate mask (granularity must match element type) |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Result vector |

**Example**:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.vector_compute","symbol":"compute_ops_vector_probe","compile":{"BLOCK":128}} -->
```python
exp_vec = pto.vexp(s_row, col_mask)
```

---

### 8.2.2 Binary vector ops

#### `pto.vadd(v0: VRegType, v1: VRegType, mask: MaskType) -> VRegType`
#### `pto.vsub(v0: VRegType, v1: VRegType, mask: MaskType) -> VRegType`
#### `pto.vmul(v0: VRegType, v1: VRegType, mask: MaskType) -> VRegType`
#### `pto.vdiv(v0: VRegType, v1: VRegType, mask: MaskType, *, precision: str = None) -> VRegType`
#### `pto.vmax(v0: VRegType, v1: VRegType, mask: MaskType) -> VRegType`
#### `pto.vmin(v0: VRegType, v1: VRegType, mask: MaskType) -> VRegType`

**Description**: Element-wise binary operation: `result[i] = v0[i] <op> v1[i]` for lanes where `mask[i]` is true.

For `pto.vdiv`, `precision` names an `DivAlgo` algorithm (see
[Division algorithms](#division-algorithms)). The three software selectors are
expanded through SoftLib, which can substantially increase the generated
instruction count and execution latency; the native selectors keep the ordinary
vector division path.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `v0` | `VRegType` | First operand vector |
| `v1` | `VRegType` | Second operand vector |
| `mask` | `MaskType` | Predicate mask |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Result vector |


---

### 8.2.3 Carry vector ops

#### `pto.vaddc(v0: VRegType, v1: VRegType, mask: MaskType) -> (VRegType, MaskType)`
#### `pto.vsubc(v0: VRegType, v1: VRegType, mask: MaskType) -> (VRegType, MaskType)`
#### `pto.vaddcs(v0: VRegType, v1: VRegType, carry_in: MaskType, mask: MaskType) -> (VRegType, MaskType)`
#### `pto.vsubcs(v0: VRegType, v1: VRegType, carry_in: MaskType, mask: MaskType) -> (VRegType, MaskType)`

**Description**: Carry-family operations compute lane-wise integer arithmetic and return both the arithmetic result and a per-lane carry predicate. `vsubc` and `vsubcs` use the carry predicate as **not-borrow**: `carry[i] = 1` means the subtraction completed without borrow, and `carry[i] = 0` means a borrow occurred. The comparison in this definition is unsigned, even for `si32` vectors.

For `pto.vsubc`, each active lane `i` obeys:

```text
difference[i] = (v0[i] - v1[i]) modulo 2^32
carry[i] = (uint32(v0[i]) >= uint32(v1[i]))
```

The subtraction result is reduced modulo `2^32`. Carry-family operations
support only `i32`, `si32`, and `ui32` vector elements. The two input vectors
must have the same type. Both `mask` and the returned `carry` must use `b32`
granularity, for example `pto.pset_b32(...)`. Inactive lanes have unspecified
result values.

```python
mask32 = pto.make_mask(pto.ui32, pto.MaskPattern.ALL)
difference, carry = pto.vsubc(lhs_u32, rhs_u32, mask32)
```

For `pto.vsubcs`, each active lane `i` obeys:

```text
difference[i] = (v0[i] - v1[i] - (1 - carry_in[i])) modulo 2^32
carry_out[i] = (uint32(v0[i]) >= uint32(v1[i]) + (1 - carry_in[i]))
```

Here `carry_in[i] = 1` means no incoming borrow and `carry_in[i] = 0` means
an incoming borrow. The returned `carry_out[i]` uses the same not-borrow
polarity: `1` means no borrow and `0` means borrow. The comparison is unsigned,
even for `si32` vectors.

---

**Bitwise binary ops** (integer types only):

| Op | Semantics |
|----|-----------|
| `pto.vand(v0, v1, mask) -> VRegType` | `v0 & v1` |
| `pto.vor(v0, v1, mask) -> VRegType` | `v0 \| v1` |
| `pto.vxor(v0, v1, mask) -> VRegType` | `v0 ^ v1` |
| `pto.vshl(vec, shift, mask) -> VRegType` | `vec << shift` (per-element) |
| `pto.vshr(vec, shift, mask) -> VRegType` | `vec >> shift` (per-element) |

For `pto.vshl` and `pto.vshr`, `vec` must use an integer element type. The
`shift` vector must have the same lane count and element bit width as `vec`.
PTODSL normalizes `shift` to signed `siW`, where `W` is the element bit width;
the result has the same type as `vec`. The right-shift mode of `pto.vshr` is
not defined by the current contract.

---

### 8.2.4 Vector-scalar ops

#### `pto.vadds(vec: VRegType, scalar: ScalarType, mask: MaskType) -> VRegType`
#### `pto.vsubs(vec: VRegType, scalar: ScalarType, mask: MaskType) -> VRegType`
#### `pto.vmuls(vec: VRegType, scalar: ScalarType, mask: MaskType) -> VRegType`
#### `pto.vmaxs(vec: VRegType, scalar: ScalarType, mask: MaskType) -> VRegType`
#### `pto.vmins(vec: VRegType, scalar: ScalarType, mask: MaskType) -> VRegType`

**Description**: Element-wise `result[i] = vec[i] <op> scalar`. The scalar is broadcast to all active lanes.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `vec` | `VRegType` | Input vector |
| `scalar` | `ScalarType` | Scalar operand (uniform across all lanes) |
| `mask` | `MaskType` | Predicate mask |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Result vector |

**Example** — subtract row max from score row (online softmax):

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.vector_compute","symbol":"compute_ops_vector_probe","compile":{"BLOCK":128}} -->
```python
s_shifted = pto.vsubs(s_row, m_next, col_mask)
```

---

#### `pto.vlrelu(vec: VRegType, alpha: ScalarType, mask: MaskType) -> VRegType`

**Description**: Leaky ReLU — `vec[i] >= 0 ? vec[i] : alpha * vec[i]`.

#### `pto.vshls(vec: VRegType, scalar: ScalarType, mask: MaskType) -> VRegType`
#### `pto.vshrs(vec: VRegType, scalar: ScalarType, mask: MaskType) -> VRegType`

**Description**: Uniform integer shift by a scalar amount. PTODSL coerces
`scalar` to signless `i16`, matching the VPTO `vshls`/`vshrs` requirement.

#### `pto.vands(vec: VRegType, scalar: ScalarType, mask: MaskType) -> VRegType`
#### `pto.vors(vec: VRegType, scalar: ScalarType, mask: MaskType) -> VRegType`
#### `pto.vxors(vec: VRegType, scalar: ScalarType, mask: MaskType) -> VRegType`

**Description**: Vector/scalar bitwise ops. PTODSL lowers these surface helpers
as `vbr(scalar)` followed by `vand(...)`, `vor(...)`, or `vxor(...)`.

---

### 8.2.4.1 Vector duplication: `pto.vdup`

#### `pto.vdup(input: ScalarType, mask: MaskType) -> VRegType`
#### `pto.vdup(input: VRegType, mask: MaskType, position: PositionMode = PositionMode.LOWEST) -> VRegType`

**Description**: Duplicate a scalar value or one selected vector element into
the active lanes of a destination vector.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `input` | `ScalarType` or `VRegType` | Input scalar or source vector |
| `mask` | `MaskType` | Predicate mask controlling which lanes are written |
| `position` | `PositionMode` | Optional enum for the vector-input overload, selecting the source vector element to duplicate (default: `PositionMode.LOWEST`) |

**Position Mode Enum**:

| Enum Value | Meaning |
|------------|---------|
| `pto.PositionMode.LOWEST` | Duplicate the lowest-index source lane |
| `pto.PositionMode.HIGHEST` | Duplicate the highest-index source lane |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Vector whose active lanes receive the duplicated value |

**Constraints**:

- `mask` granularity must match the destination vector element type. For example, `f32`/`i32`/`si32`/`ui32` vectors require `mask_b32`.
- When `input` is a scalar, the scalar value is duplicated to every active lane.
- When `input` is a vector, `position` selects one source element and that value is duplicated to every active lane.
- The scalar overload does not accept `position`.
- Supported scalar types are the 8/16/32-bit integer families (`i*`, `si*`, `ui*`) plus `f16`, `bf16`, and `f32`.
- Inactive lanes follow VPTO predicate semantics and are not guaranteed to carry meaningful values for subsequent masked-off use.

**Example**:

```python
mask32 = pto.make_mask(pto.f32, pto.MaskPattern.ALL)

# Duplicate a scalar into all active lanes.
broadcast = pto.vdup(3.14, mask32)
seed = pto.vdup(pto.f32("-inf"), mask32)

# Assume `vec` is an existing f32 vector register value.
vec = pto.vlds(src, 0)

# Duplicate the lowest source lane to all active lanes.
dup_lowest = pto.vdup(vec, mask32)

# Duplicate the highest source lane to all active lanes.
dup_highest = pto.vdup(vec, mask32, pto.PositionMode.HIGHEST)
```

---

### 8.2.5 Full-vector and group reductions

#### Full-vector reductions

All three row reduction entry points accept only 16/32-bit integers
(signless, signed, or unsigned), `f16`, and `f32`. Eight-bit integers, BF16,
FP8, and HiF8 are rejected before IR emission; convert them explicitly first.
`pto.vcadd` widens 16-bit integer results to 32 bits with matching signedness
and half as many lanes. Other supported input types retain their result type.

The A5 VPTO TileLib implementations of `trowmax`, `trowmin`, `trowargmax`,
and `trowargmin` use these row operations and follow the vector source-type
restriction, with one addition: on A5, the `trowmax` and `trowmin` tile
entries also accept `i8`/`si8`/`ui8` sources. Their template widens 8-bit
rows losslessly to 16 bits for the vector reduction, so no explicit
conversion is needed for row min/max. `trowsum`, `trowprod`, and the arg
reductions still reject 8-bit sources; the template selector rejects all
unsupported source types.

#### `pto.vcadd(vec: VRegType, mask: MaskType) -> VRegType`

**Description**: Full-vector sum reduction. Result placed in lane 0.

**Types**: 16/32-bit integers (signed, unsigned, or signless), `f16`, and `f32`.
Eight-bit integer inputs are rejected; explicitly convert to a supported type
before reducing. A 16-bit integer input returns 32-bit integer elements with the
same signedness and half as many lanes. Other supported inputs preserve their
vector type.

#### `pto.vcmax(vec: VRegType, mask: MaskType) -> VRegType`

**Description**: Full-vector max with argmax. Result lane 0 = max value, lane 1 = max index.

#### `pto.vcmin(vec: VRegType, mask: MaskType) -> VRegType`

**Description**: Full-vector min with argmin. Result lane 0 = min value, lane 1 = min index.

---

#### Group reductions (per-VLane)

These reduce within each hardware vector lane group (typically 8 groups per vector). Useful when a vector register holds multiple independent sub-vectors that need separate reductions.

#### `pto.vcgadd(vec: VRegType, mask: MaskType) -> VRegType`
#### `pto.vcgmax(vec: VRegType, mask: MaskType) -> VRegType`
#### `pto.vcgmin(vec: VRegType, mask: MaskType) -> VRegType`

**Description**: Per-group sum, max, or min. Each group's result remains in the first lane of that group and the remaining lanes are zero. The result stays in a vector register; use `pto.vdup(..., position="LOWEST")` only when the lowest group result must be broadcast.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `vec` | `VRegType` | Input vector |
| `mask` | `MaskType` | Predicate mask |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Per-group reduction results in the first lane of each group |

**Example** — retain per-group max and sum results:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.vector_compute","symbol":"compute_ops_vector_probe","compile":{"BLOCK":128}} -->
```python
group_max = pto.vcgmax(s_row, col_mask)
group_sum = pto.vcgadd(p_row, col_mask)
```

---

#### `pto.vcpadd(vec: VRegType, mask: MaskType) -> VRegType`

**Description**: Inclusive prefix sum (scan). `result[i] = sum_{k=0}^{i} vec[k]` for active lanes. f16 and f32 only.

---

#### `pto.dhistv2(acc: VRegType, source: VRegType, mask: MaskType, bin_val: ScalarType) -> VRegType`

**Description**: Update a distribution histogram from active 8-bit source
lanes. `acc` supplies the incoming 128 16-bit bin accumulators, and the result
contains the updated accumulators.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `acc` | `VRegType` | 128-lane, 16-bit integer accumulator vector |
| `source` | `VRegType` | 256-lane, 8-bit integer sample vector |
| `mask` | `MaskType` | `b8` predicate selecting active source lanes |
| `bin_val` | `ScalarType` | `i32` histogram bin/control operand |

**Returns**: A vector with exactly the same type as `acc`.

The frontend forwards these operands to the VPTO operation; PTOAS verification
rejects an incompatible accumulator, source, mask granularity, or bin type.

---

### 8.2.6 Fused and compound ops

These combine an arithmetic operation with a math function or activation in a single instruction.

#### `pto.vexpdif(vec: VRegType, max_vec: VRegType, mask: MaskType, *, part: PartMode | None = None) -> VRegType`

**Description**: `exp(vec[i] - max_vec[i])` — the stable softmax numerator. `part` selects which 16-bit half of every 32-bit lane feeds the mixed precision subtraction: `EVEN` or `ODD`. `f16` inputs pack two elements per 32-bit lane and consume only one half per instruction, so they must pass `part` explicitly; `f32` inputs are covered by a single instruction that computes the whole vector, so `part` may be omitted. The result keeps the same `VRegType` as the input vector.

---

#### `pto.vaxpy(alpha: ScalarType, x: VRegType, y: VRegType, mask: MaskType) -> VRegType`

**Description**: Fused multiply-add: `alpha * x[i] + y[i]`.

#### `pto.vmula(acc: VRegType, lhs: VRegType, rhs: VRegType, mask: MaskType) -> VRegType`

**Description**: Fused multiply-add with an explicit accumulator:
`acc[i] + lhs[i] * rhs[i]`.

---

#### `pto.vmula(acc: VRegType, lhs: VRegType, rhs: VRegType, mask: MaskType) -> VRegType`

**Description**: Fused multiply-add: `acc[i] + lhs[i] * rhs[i]` (single rounding).

---

#### `pto.vmadd(acc: VRegType, lhs: VRegType, rhs: VRegType, mask: MaskType) -> VRegType`

**Description**: Fused multiply-add: `acc[i] * lhs[i] + rhs[i]` (single rounding).

---

#### `pto.vaddrelu(v0: VRegType, v1: VRegType, mask: MaskType) -> VRegType`

**Description**: `max(0, v0[i] + v1[i])` — fused add + ReLU.

#### `pto.vsubrelu(v0: VRegType, v1: VRegType, mask: MaskType) -> VRegType`

**Description**: `max(0, v0[i] - v1[i])` — fused sub + ReLU.

---

#### `pto.vmulscvt(src: VRegType, scalar: ScalarType, mask: MaskType, *, rnd: VcvtRoundMode, part: PartMode) -> VRegType`

**Description**: Fused multiply-by-scalar and type conversion. Computes `cvt_rnd(src[i] * scalar)` for active lanes. The destination vector's element type is the conversion target; it must be a legal narrower type than the source. This is a core micro-op in hand-written softmax/attention kernels for fusing the scale step into the downcast.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `VRegType` | Input vector (wider element type) |
| `scalar` | `ScalarType` | Scale factor (multiplied element-wise before conversion) |
| `mask` | `MaskType` | Predicate mask gating which lanes participate |
| `rnd` | `VcvtRoundMode` | Rounding mode used by the cast stage |
| `part` | `PartMode` | `EVEN` or `ODD` — selects which half of the vector is processed |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Converted vector (narrower element type) |

**Example** — softmax scale-and-downcast:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.vector_compute","symbol":"compute_ops_vector_probe","compile":{"BLOCK":128}} -->
```python
# f32 -> f16 with scale factor 1.0
exp_f16_even = pto.vmulscvt(exp_f32_even, 1.0, mask, rnd=pto.VcvtRoundMode.A, part=pto.PartMode.EVEN)
exp_f16_odd  = pto.vmulscvt(exp_f32_odd, 1.0, mask, rnd=pto.VcvtRoundMode.A, part=pto.PartMode.ODD)
```

**Constraints**:
- The source and result vector types must form a legal dtype pair. Current PTOAS support for this fused op is the A5 `f32 -> f16` packed form.
- `rnd` and `part` must be provided explicitly — there is no default to prevent accidental authoring of the packed half-width form.
- Current PTOAS lowering accepts `rnd=VcvtRoundMode.A` for `vmulscvt`.

---

### 8.2.7 Comparison and selection

#### `pto.vcmp(v0: VRegType, v1: VRegType, seed_mask: MaskType, cmp_mode: CmpMode) -> MaskType`

**Description**: Element-wise comparison producing a predicate mask. `seed_mask` selects which lanes participate; the result inherits its granularity (e.g., `mask_b32` for f32).

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `v0` | `VRegType` | First operand |
| `v1` | `VRegType` | Second operand |
| `seed_mask` | `MaskType` | Seed mask gating participation |
| `cmp_mode` | `CmpMode` | `EQ`, `NE`, `LT`, `LE`, `GT`, `GE` |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `pred` | `MaskType` | Result predicate mask |

---

#### `pto.vcmps(vec: VRegType, scalar: ScalarType, seed_mask: MaskType, cmp_mode: CmpMode) -> MaskType`

**Description**: Vector-scalar comparison. Same semantics as `vcmp` with a uniform scalar second operand.

---

#### `pto.vsel(true_v: VRegType, false_v: VRegType, mask: MaskType) -> VRegType`

**Description**: Per-lane select: `mask[i] ? true_v[i] : false_v[i]`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `true_v` | `VRegType` | Values when mask is true |
| `false_v` | `VRegType` | Values when mask is false |
| `mask` | `MaskType` | Selection predicate |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Selected vector |

---

### 8.2.8 Vector type conversion and packing

These ops change the element type or layout of vector registers. They are distinct from the tile-level `tile.cvt` — they operate on `VRegType` values inside `@pto.tileop` and are the explicit micro-op counterparts to higher-level conversion helpers.

#### `pto.vcvt(src: VRegType, to_dtype: DType, mask: MaskType, *, rnd: VcvtRoundMode | None = None, sat: VcvtSatMode | None = None, part: VcvtPartMode | None = None) -> VRegType`

**Description**: Generic vector type conversion. Converts the element type of `src` to the target element type requested by `to_dtype`, and PTODSL infers the result `VRegType` from that dtype. Supports narrowing conversions (e.g., `f32 -> f16`), widening conversions, and same-width re-interpretations (subject to hardware legality). This is the explicit micro-op form of vector convert — use it when authoring conversion steps directly rather than relying on fused ops like `vmulscvt`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `VRegType` | Input vector (source element type) |
| `to_dtype` | `DType` | Target element type. PTODSL infers the destination `VRegType` lane count from the fixed 256-byte vector width |
| `mask` | `MaskType` | Predicate mask gating which lanes participate |
| `rnd` | `VcvtRoundMode` or `None` | Optional rounding mode token |
| `sat` | `VcvtSatMode` or `None` | Optional saturation mode token |
| `part` | `VcvtPartMode` or `None` | Optional part selector for width-changing conversions and packed placement forms |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Converted vector with element type `to_dtype` and the lane count implied by that dtype |

**Constraints**:
- Source and result dtype pair must be a legal hardware conversion. Illegal pairs (e.g., unsupported narrowing/widening combinations) are rejected at frontend time.
- `f32 -> f8e4m3/f8e5m2` requires `rnd=R/A/H/Z`, `sat`, and `part=P0/P1/P2/P3`.
- `f32 -> hif8` requires `rnd=A/H`, `sat`, and `part=P0/P1/P2/P3`.
- `f16/bf16 -> f8e4m3/f8e5m2` requires `rnd=R/A/F/Z/C`, `sat`, and `part=EVEN/ODD`.
- `f16 -> hif8` requires `rnd=A/H`, `sat`, and `part=EVEN/ODD`.
- `f16 -> bf16` requires `rnd=R/A/F/Z/C`; it does not take `sat` or `part`.
- `bf16 -> f4e1m2x2/f4e2m1x2` requires `rnd=R/A/F/Z/C` and `part=P0/P1/P2/P3`; it does not take `sat`.
- `f8e4m3/f8e5m2/hif8 -> f32` and `f4e1m2x2/f4e2m1x2 -> bf16` require `part=P0/P1/P2/P3`; they do not take `rnd` or `sat`.

**Example**:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.vector_compute","symbol":"compute_ops_vector_probe","compile":{"BLOCK":128}} -->
```python
vec_f16 = pto.vcvt(
    vec_f32,
    pto.f16,
    mask32_full,
    rnd=pto.VcvtRoundMode.R,
    sat=pto.VcvtSatMode.SAT,
    part=pto.VcvtPartMode.EVEN,
)
```

Low-precision packed conversion:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.vector_compute","symbol":"compute_ops_vector_probe","compile":{"BLOCK":128}} -->
```python
vec_f8 = pto.vcvt(
    vec_f32,
    pto.f8e4m3,
    mask32_full,
    rnd=pto.VcvtRoundMode.R,
    sat=pto.VcvtSatMode.NOSAT,
    part=pto.VcvtPartMode.P0,
)
vec_f32_roundtrip = pto.vcvt(vec_f8, pto.f32, pto.pset_b8(pto.MaskPattern.ALL), part=pto.VcvtPartMode.P0)
```

---

#### `pto.vpack(src: VRegType, part: VPackPart) -> VRegType`

**Description**: Pack (narrow) an integer vector register into an unsigned result register with half the element width. The `part` selector determines which half of the source lanes are kept: `LOWER` packs the lower half, `HIGHER` packs the upper half. The result vector has the same total bit width but twice as many lanes at half the element width. This is the primary micro-op for collapsing intermediate wider-type integer results into compact narrower-type storage.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `VRegType` | Input vector (wider element type) |
| `part` | `VPackPart` | `LOWER` or `HIGHER` — which half of source lanes to pack |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Packed vector (narrower element type, twice as many lanes) |

**Constraints**:
- `part` must be a valid `VPackPart` value. Only `LOWER` and `HIGHER` are accepted.
- Source shape must be compatible with the pack operation (typically a vector with
  fewer lanes of a wider integer type, e.g. 64×i32/u32 → 128×u16).
- The source and result vector element types must form a legal widen/narrow pair.
  Illegal combinations are rejected at frontend time.

**Example** — pack i32 vector halves into u16 vectors for strided store:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.vector_compute","symbol":"compute_ops_vector_probe","compile":{"BLOCK":128}} -->
```python
# vec_i32: 64×i32 = 256 bytes
packed_low  = pto.vpack(vec_i32, pto.VPackPart.LOWER)   # lower 64 lanes -> 128×u16
packed_high = pto.vpack(vec_i32, pto.VPackPart.HIGHER)  # upper 64 lanes -> 128×u16
```

---

#### `pto.vunpack(src: VRegType, part: IndexLike) -> VRegType`

**Description**: Widen the selected half of an integer vector. `part=0`
selects the lower half and `part=1` selects the higher half. The result has
half as many lanes, twice the element width, and the same total payload size.

**Signedness rule**:

- Signed input uses `pto.vsunpack`, sign-extends, and produces a signed result.
- Unsigned input uses `pto.vzunpack`, zero-extends, and produces an unsigned result.
- Signless input follows `pto.vpack`'s convention: it uses `pto.vzunpack` and
  produces an explicitly unsigned result.

For example, `si8` produces `si16`, while both `ui8` and signless `i8`
produce `ui16`. Likewise, `si16` produces `si32`, while `ui16` and signless
`i16` produce `ui32`.

**Constraints**:

- Only 8-bit to 16-bit and 16-bit to 32-bit widening are supported.
- The source lane count must be even.
- A statically known `part` must be `0` or `1`; a dynamic index must evaluate
  to one of those values at runtime.

For example, unpacking the lower half of `!pto.vreg<256xsi8>` with `part=0`
produces `!pto.vreg<128xsi16>`. Unpacking the higher half of signless
`!pto.vreg<256xi8>` with `part=1` produces `!pto.vreg<128xui16>`.

---

### 8.2.8.1 Index generation

#### `pto.vci(base: ScalarType | int, order: OrderMode | None = None) -> VRegType`

**Description**: Generate a lane-index vector starting from `base`. When the
base is a Python `int`, PTODSL defaults it to `i32`. To control the result
dtype, materialize a typed scalar explicitly before calling `vci`.

**Examples**:

```python
idx_i32 = pto.vci(0)
idx_i8 = pto.vci(pto.i8(0), pto.OrderMode.ASC)
typed_idx = pto.vci(pto.i32(16), order=pto.OrderMode.ASC)
```

---

### 8.2.9 Vector rearrangement

These ops rearrange data between vector registers without touching UB memory.
They are useful for switching between interleaved layouts (`x0, y0, x1, y1,
...`) and split layouts (`x...`, `y...`) inside `@pto.simd`.

#### `pto.vsqz(vec: VRegType, mask: MaskType) -> VRegType`

**Description**: Compact the active lanes of a vector register toward the
front while preserving their relative order. Lanes are scanned from low to
high; lanes for which `mask` is `true` are kept, and the kept elements are
moved to the lowest result lanes in their original source order. The trailing
lanes that are no longer occupied are zero-filled according to the underlying
ISA specification. This is a register compaction: it reorganizes vector
contents but does not itself perform any store.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `vec` | `VRegType` | Source vector register |
| `mask` | `MaskType` | Lane predicate selecting the elements to compact |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Compacted vector; same `VRegType` as `vec` |

**Constraints**:
- The result `VRegType` is identical to the input `vec` `VRegType`; the result
  type is inferred from `vec` and cannot be supplied separately.
- The relative order of the active lanes is preserved.
- Trailing lanes that are not filled by active elements are zero-filled per
  the underlying ISA semantics.
- Low-precision vregs are outside the general-purpose compute/rearrangement
  surface; `vsqz` does not accept them.
- `vsqz` is register compaction only — it does not execute a store. There is
  no `mode` or `stored` parameter; the underlying PTOAS emitter determines
  store hints (such as for `pto.vstur`) from surrounding user code, not from
  `vsqz` arguments.

**Example** — compact the active lanes of a row, then store the dense prefix to
a UB base through the alignment-coupled store chain. `vsqz` only compacts the
register; the dense store must be performed with `pto.vstur` (the required
consumer that lets the VPTO LLVM emitter set `VSQZ #st=1`), followed by
`pto.vstar` to flush the trailing bytes. `pto.vstur` takes its store length
from SPR `SQZN`, which only `pto.vsqz` writes, and only when the `VSQZ #st`
hint is 1; `pto.init_align` does not initialize it. Keep the `vsqz` result
feeding the `vstur` (directly or through `pto.vbitcast`) in the same
function — that is what makes the emitter set `#st=1`, and the verifier
rejects the store otherwise. If `SQZN` is Undefined, the store length — and
therefore whether and what it writes — is undefined. The 1:1
`VSTUR` / `VSQZ #st=1` FIFO pairing is still the programmer's/emitter's
responsibility. See
[the `vstur` requirement](07-data-movement-ops.md#stateful-store-family).
Do **not** feed the compacted vector
back to `pto.vsts(..., mask)` with the original mask — the original mask selects
source lanes, not the compacted positions, so it would write the surviving
elements to the wrong destinations.

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.vector_compute","symbol":"compute_ops_vector_probe","compile":{"BLOCK":128}} -->
```python
compacted = pto.vsqz(s_row, col_mask)
store_base = pto.addptr(out_tile.as_ptr(), pto.const(0, dtype=pto.index))
align0 = pto.init_align()
align1 = pto.vstur(align0, compacted, store_base, pto.PostUpdate.ON)
pto.vstar(align1, store_base)
```

---

#### `pto.vusqz(vec: VRegType, mask: MaskType) -> VRegType`

**Description**: Generate exclusive prefix counts from `mask`. Result lane
`i` contains the number of active predicate lanes before lane `i`; therefore
lane 0 is always zero. `vec` is retained by the VPTO interface for operand
compatibility, while the observable count values are determined by `mask`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `vec` | `VRegType` | Signed or signless 8-, 16-, or 32-bit integer carrier |
| `mask` | `MaskType` | Predicate from which prefix counts are generated |

**Returns**: A prefix-count vector with exactly the same type as `vec`.
Unsigned carrier element types and widths other than 8, 16, or 32 bits are
rejected by PTOAS verification.

---

#### `pto.vintlv(lhs: VRegType, rhs: VRegType) -> tuple[VRegType, VRegType]`

**Description**: Interleave two vectors lane-by-lane and return the result as a
pair of vector registers. The first result contains the interleaved lower half
of the logical output stream; the second result contains the upper half.

For a vector with `N` lanes:

- `low = [lhs[0], rhs[0], lhs[1], rhs[1], ..., lhs[N/2 - 1], rhs[N/2 - 1]]`
- `high = [lhs[N/2], rhs[N/2], lhs[N/2 + 1], rhs[N/2 + 1], ..., lhs[N - 1], rhs[N - 1]]`

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `lhs` | `VRegType` | First source vector |
| `rhs` | `VRegType` | Second source vector |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `low` | `VRegType` | Interleaved lower half |
| `high` | `VRegType` | Interleaved upper half |

**Constraints**:
- `lhs` and `rhs` must have exactly the same `VRegType`.
- The two returned vectors form one logical interleaved result pair; preserve
  their ordering when passing them to later ops such as `vdintlv`.

---

#### `pto.vdintlv(lhs: VRegType, rhs: VRegType) -> tuple[VRegType, VRegType]`

**Description**: Deinterleave a previously interleaved vector pair. This is the
inverse of `vintlv`: it separates the even-position and odd-position lanes of
the logical input stream into two output vectors.

For a vector with `N` lanes:

- `low = [lhs[0], lhs[2], lhs[4], ..., rhs[0], rhs[2], rhs[4], ...]`
- `high = [lhs[1], lhs[3], lhs[5], ..., rhs[1], rhs[3], rhs[5], ...]`

If `(packed_low, packed_high) = pto.vintlv(a, b)`, then
`pto.vdintlv(packed_low, packed_high)` reconstructs `(a, b)`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `lhs` | `VRegType` | Lower half of the interleaved input stream |
| `rhs` | `VRegType` | Upper half of the interleaved input stream |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `low` | `VRegType` | Lanes from even interleaved positions |
| `high` | `VRegType` | Lanes from odd interleaved positions |

**Constraints**:
- `lhs` and `rhs` must have exactly the same `VRegType`.
- `lhs` and `rhs` are interpreted as an ordered pair. Swapping them changes the
  reconstructed lane order.

**Example** — interleave two channels and recover them later:

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"compute_ops.vector_compute","symbol":"compute_ops_vector_probe","compile":{"BLOCK":128}} -->
```python
packed_low, packed_high = pto.vintlv(vec_f32, vec_f32)
even_lanes, odd_lanes = pto.vdintlv(packed_low, packed_high)
```

---

### 8.2.10 Vector compute quick reference

| Category | Operations |
|----------|------------|
| Unary | `vexp`, `vln`, `vsqrt`, `vabs`, `vneg`, `vrec`, `vrsqrt`, `vrelu`, `vnot` |
| Binary | `vadd`, `vsub`, `vmul`, `vdiv`, `vmax`, `vmin`, `vand`, `vor`, `vxor`, `vshl`, `vshr` |
| Carry | `vaddc`, `vsubc`, `vaddcs`, `vsubcs` |
| Vector-scalar | `vadds`, `vsubs`, `vmuls`, `vmaxs`, `vmins`, `vlrelu`, `vands`, `vors`, `vxors`, `vshls`, `vshrs` |
| Broadcast | `vbr`, `vdup` |
| Full reduction | `vcadd`, `vcmax`, `vcmin`, `dhistv2` |
| Group reduction | `vcgadd`, `vcgmax`, `vcgmin` |
| Scan | `vcpadd` |
| Fused | `vexpdif`, `vaxpy`, `vmula`, `vmadd`, `vaddrelu`, `vsubrelu`, `vmulscvt` |
| Compare/select | `vcmp`, `vcmps`, `vsel` |
| Conversion | `vcvt`, `vpack`, `vunpack`, `vbitcast`, `pbitcast` |
| Index generation | `vci` |
| Rearrangement | `vsqz`, `vusqz`, `vintlv`, `vdintlv` |

---

## 8.3 Cube compute (L3 — `@pto.tileop`)

The Cube unit performs matrix multiplication. Its operands are typed pointers into cube-local buffers — L0A (left operand), L0B (right operand), L0C (accumulator), and BIAS. Cube data movement (`mte_l1_l0a`, `mte_l1_l0b`, `mte_l0c_ub`, etc.) was covered in Section 7.5; this section covers the compute instruction itself.

### 8.3.1 Matrix multiply: `pto.mad`

#### `pto.mad(lhs: PtrType, rhs: PtrType, dst: PtrType, m: int, n: int, k: int, *, unit_flag: pto.MadUnitFlagMode | None = None, disable_gemv: bool = False, sat: pto.SatMode | None = None, tf32_mode: pto.Tf32Mode | None = None, n_dir: bool = False) -> None`

**Description**: Zero-initialized matrix multiply: `dst[M×N] = lhs[M×K] * rhs[K×N]`. `lhs` is an L0A pointer, `rhs` is an L0B pointer, `dst` is an L0C pointer.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `lhs` | `PtrType` (L0A) | Left operand matrix (M × K) |
| `rhs` | `PtrType` (L0B) | Right operand matrix (K × N) |
| `dst` | `PtrType` (L0C) | Destination accumulator (M × N) |
| `m` | `int` | M dimension size |
| `k` | `int` | K dimension (inner/reduction dimension) |
| `n` | `int` | N dimension size |
| `unit_flag` | `pto.MadUnitFlagMode` or `None` | Optional producer unit-flag clause: `CHECK_ONLY` or `CHECK_AND_SET` |
| `disable_gemv` | `bool` | Force normal matmul operand layout instead of GEMV specialization |
| `sat` | `pto.SatMode` or `None` | Optional saturation clause: `ON` or `OFF` |
| `tf32_mode` | `pto.Tf32Mode` or `None` | Optional TF32 rounding mode for f32/f32/f32 `mad*`: `ROUND_EVEN` or `ROUND_AWAY` |
| `n_dir` | `bool` | Request N-direction production order for compatible schedules |

**Returns**: None (writes to `dst` in L0C).

---

#### `pto.mad_acc(lhs: PtrType, rhs: PtrType, dst: PtrType, m: int, n: int, k: int, *, unit_flag: pto.MadUnitFlagMode | None = None, disable_gemv: bool = False, sat: pto.SatMode | None = None, tf32_mode: pto.Tf32Mode | None = None, n_dir: bool = False) -> None`

**Description**: Accumulating matrix multiply: `dst[M×N] += lhs[M×K] * rhs[K×N]`. `dst` must already hold a prior accumulation result.

---

#### `pto.mad_bias(lhs: PtrType, rhs: PtrType, dst: PtrType, bias: PtrType, m: int, n: int, k: int, *, unit_flag: pto.MadUnitFlagMode | None = None, disable_gemv: bool = False, sat: pto.SatMode | None = None, tf32_mode: pto.Tf32Mode | None = None, n_dir: bool = False) -> None`

**Description**: Bias-initialized matrix multiply: `dst[M×N] = lhs[M×K] * rhs[K×N] + bias[M×N]`. `bias` is a BIAS pointer.

---

#### `pto.mad_mx(lhs: PtrType, rhs: PtrType, dst: PtrType, m: int, n: int, k: int, *, unit_flag: pto.MadUnitFlagMode | None = None, disable_gemv: bool = False, sat: pto.SatMode | None = None, n_dir: bool = False) -> None`

**Description**: MX-format zero-initialized matrix multiply. This variant is intended for MX-enabled operand formats with their associated scale data already staged into cube-local buffers by `pto.mte_l1_l0a_mx` / `pto.mte_l1_l0b_mx`.

---

#### `pto.mad_mx_acc(lhs: PtrType, rhs: PtrType, dst: PtrType, m: int, n: int, k: int, *, unit_flag: pto.MadUnitFlagMode | None = None, disable_gemv: bool = False, sat: pto.SatMode | None = None, n_dir: bool = False) -> None`

**Description**: MX-format accumulating matrix multiply: `dst[M×N] += lhs[M×K] * rhs[K×N]`.

---

#### `pto.mad_mx_bias(lhs: PtrType, rhs: PtrType, dst: PtrType, bias: PtrType, m: int, n: int, k: int, *, unit_flag: pto.MadUnitFlagMode | None = None, disable_gemv: bool = False, sat: pto.SatMode | None = None, n_dir: bool = False) -> None`

**Description**: MX-format bias-initialized matrix multiply: `dst[M×N] = lhs[M×K] * rhs[K×N] + bias[M×N]`.

MX variants intentionally do not expose `tf32_mode`; that clause is only valid for f32/f32/f32 non-MX `mad`, `mad_acc`, and `mad_bias`.

**MX low-precision notes**:
- MX cube paths are A5-only.
- Supported MX operand pairs include mixed `f8e4m3`/`f8e5m2` and mixed `f4e1m2x2`/`f4e2m1x2` combinations.
- `sat` is valid on the MX surfaces and lowers to the same `sat` / `nosat` clause family as non-MX `mad*`.
- The scale payload is not passed directly to `mad_mx*`; it is carried by the staged L0A/L0B MX buffers and must satisfy the scale-tile layout requirements documented for `pto.tile.matmul_mx*`.

---

### 8.3.2 MAD common clauses

All `mad*` APIs accept TileLang-compatible keyword clauses. The wrapper lowers these keywords to the VPTO custom assembly clauses shown below.

| Keyword | Values | Lowered clause |
|---------|--------|----------------|
| `unit_flag` | `pto.MadUnitFlagMode.CHECK_ONLY`, `CHECK_AND_SET`, or `None` | `unit_flag(check_only)` / `unit_flag(check_and_set)` |
| `disable_gemv` | `True` / `False` | `disable_gemv` when true |
| `sat` | `pto.SatMode.ON`, `OFF`, or `None` | `sat` / `nosat` |
| `tf32_mode` | `pto.Tf32Mode.ROUND_EVEN`, `ROUND_AWAY`, or `None` | `tf32_mode(round_even)` / `tf32_mode(round_away)`; f32/f32/f32 non-MX only |
| `n_dir` | `True` / `False` | `n_dir` when true |

Example:

```python
pto.mad(
    lhs_l0a.as_ptr(),
    rhs_l0b.as_ptr(),
    acc_l0c.as_ptr(),
    m,
    n,
    k,
    unit_flag=pto.MadUnitFlagMode.CHECK_ONLY,
    disable_gemv=True,
    sat=pto.SatMode.OFF,
    tf32_mode=pto.Tf32Mode.ROUND_EVEN,
    n_dir=True,
)
```

### 8.3.2a Runtime mad flags (new)

`pto.mad`, `pto.mad_acc`, and `pto.mad_bias` additionally accept the four
control flags as **runtime values** (any `scalar.*` expression producing an
i32/i1), in addition to the static keywords above:

| Keyword | Runtime type | Meaning |
|---------|--------------|---------|
| `unit_flag` | i32 in `{0, 2, 3}` | Runtime unit-flag control; replaces the static `unit_flag(...)` clause |
| `disable_gemv` | i1 | Runtime GEMV-disable; replaces the static keyword |
| `init` | i1 | Runtime acc-init selector: 1 = zero-Cmatrix rewrite, 0 = accumulate into `dst` |
| `bias_init` | i1 | Runtime BTbuf selector on `mad_bias`: 1 = C source is the bias buffer, 0 = C source is `dst` |

A runtime value is packed into the mad `xt` immediate at expansion time and
**takes precedence over the static semantics encoded by the op kind** — this
is the documented contract, and it is what lets a template emit a single op
for a data-dependent choice instead of forking with `pto.if_`:

```python
# first sub-K block: clear or accumulate depending on a runtime flag
pto.mad_acc(
    a_l0.as_ptr(), b_l0.as_ptr(), acc.as_ptr(), m, n, k,
    init=clear_accum,                       # runtime i1
    unit_flag=scalar.select(uf == 3, pto.const(2, dtype=pto.si32), uf),
)
```

Rules:

- Passing a runtime `unit_flag`/`disable_gemv` together with the same-named
  static clause/keyword is rejected (mutually exclusive).
- Passing a **static** (Python int/bool) `init`/`bias_init` is rejected;
  the accumulate/bias-init choice is the op kind's job (`mad` vs `mad_acc`,
  `mad_bias`), and only runtime values may override it per instruction.
- The mx family (`mad_mx*`) does **not** accept runtime flags yet; passing
  one raises a `TypeError`. The IR layer already carries the operands and
  interfaces, so lifting this restriction later is additive.
- Capability probing: `ptodsl.MAD_RUNTIME_FLAGS` is the package-level
  switch declaring this support (see the tilelang PTO GEMM template for a
  downstream consumer).

### 8.3.3 Typical cube matmul pattern

A full cube matmul follows a three-stage pattern: stage operands into L0A/L0B, compute, write back to UB.

<!-- ptodsl-doc-test: {"mode":"compile_fragment","fixture":"data_movement.cube_helper","symbol":"data_movement_cube_helper_probe","compile":{"BLOCK_M":16,"BLOCK_K":16,"BLOCK_N":16}} -->
```python
@pto.tileop
def qk_matmul(q_l0a: pto.Tile, k_l0b: pto.Tile, s_acc: pto.Tile,
              m: pto.index, n: pto.index, k: pto.index):
    pto.mad(q_l0a.as_ptr(), k_l0b.as_ptr(), s_acc.as_ptr(), m, n, k)
```

The caller stages operands into L0A/L0B before invoking the helper and writes
L0C back afterward. The TileOp contains only the matrix multiply into ACC.

---

### 8.3.4 Cube compute quick reference

| Operation | Semantics |
|-----------|-----------|
| `pto.mad(lhs, rhs, dst, m, n, k, **clauses)` | `dst = lhs * rhs` (zero-init) |
| `pto.mad_acc(lhs, rhs, dst, m, n, k, **clauses)` | `dst += lhs * rhs` (accumulating) |
| `pto.mad_bias(lhs, rhs, dst, bias, m, n, k, **clauses)` | `dst = lhs * rhs + bias` |
| `pto.mad_mx(lhs, rhs, dst, m, n, k, **clauses)` | MX-format zero-init matmul |
| `pto.mad_mx_acc(lhs, rhs, dst, m, n, k, **clauses)` | MX-format accumulating matmul |
| `pto.mad_mx_bias(lhs, rhs, dst, bias, m, n, k, **clauses)` | MX-format bias-init matmul |

MX variants require MX-enabled dtypes (f8) and pre-loaded scale payloads. For most users, the standard `mad`, `mad_acc`, and `mad_bias` are the primary interface.

---

## 8.4 Builtin vector arithmetic

Builtin vector values are described in Section 4.9. They support elementwise
arithmetic in SIMT scalar code after contiguous scalar loads or explicit
`pto.Vec(...)` construction.

**Example**:

<!-- ptodsl-doc-pending: {"reason":"illustrative fragment; covered by test_jit_compile scalar contiguous vector probes"} -->
```python
x4 = pto.load(ptr, offset, contiguous=4)
rstd4 = pto.Vec(pto.f32, 4, init=rstd)
y4 = x4 * rstd4
pto.store(y4, ptr, offset)
```
