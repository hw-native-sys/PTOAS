# 4. DMA Data Movement

> **Category:** GM↔on-chip DMA for tile buffers
> **Pipelines:** PIPE_MTE2 (GM→UB), PIPE_MTE3 (UB→GM), PIPE_FIX (when source is `loc=acc`)

This chapter documents the public tile DMA instructions `pto.tload` and `pto.tstore`. Other raw scalar load/store helpers are outside the current tile-instruction subset and are not covered here.

---

## `pto.tload`

- **syntax:**
```mlir
pto.tload ins(%src : !pto.partition_tensor_view<...>)
          outs(%dst : !pto.tile_buf<...>)
          {cache_policy = #pto.load_cache_policy<l2_bypass>}
          offset = %byte_offset : i64
```
- **semantics:** Physical DMA transfer from a global partition view into a local tile buffer. For each element `(i, j)` in the destination valid region: `dst[i, j] = src[i, j]`.

**Parameter Table:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `PartitionTensorViewType` | Source partition view. |
| `dst` | `pto.tile_buf` | Destination tile buffer. |
| `cache_policy` | `LoadCachePolicyAttr` (optional) | `default` when absent; `l2_bypass` requests a non-allocating L2 path for this load. |
| `offset` | `i64` or `index` (optional operand) | Byte displacement for the L2 bypass source address. Defaults to 0. Ignored when `cache_policy` is absent or `default`. |

**Constraints:**

- Tile element type ∈ `{i8, i16, i32, i64, f16, bf16, f32}`.
- A2/A3 destination tiles use `loc=vec` or `loc=mat`.
- Destination tile element type and source partition element type must have the same bitwidth.
- Runtime: source partition extents and destination valid region must be positive.
- `l2_bypass` is supported on A2/A3 and A5.
- The optional `offset` operand is supported by the EmitC backend.
- When using `l2_bypass`, the caller supplies the byte displacement to the L2 bypass address alias for the target environment.
- The adjusted address must be valid and satisfy the source element's alignment requirements.

On A5, non-packed MX loads require `f8E8M0` source and destination elements and a destination
with `loc=mat` and `fractal=32`. For A-scale loads, both `blayout` and `slayout` must be
`row_major`. For B-scale loads, both must be `col_major`.
Matrix loads transfer pairs of scale bytes and require an even `valid_col` for `mx_a_nd` or
`mx_a_dn`. For `mx_b_nd` or `mx_b_dn`, both the physical destination row count
and `valid_row` must be even. These requirements also apply to runtime values.

An A-scale MAT tile with one static row uses a bytewise vector load.
It loads the first `valid_col` bytes of a single-row `mx_a_nd` or `mx_a_dn`
partition. The extent can be odd and must fit in the source row.
For `mx_a_dn`, the bytes read must fit within the first scale pair
(`valid_col <= 2`). For dynamic `valid_col`, the source width must be known to
be 2 from its type or a constant partition size, or the physical destination
width must be at most 2.
For runtime values, the caller must provide exactly one source row and keep
`valid_col` within its width.

**Pipeline:** `PIPE_MTE2`.

**Example:**

```mlir
pto.tload ins(%pv : !pto.partition_tensor_view<16x16xf16>)
          outs(%tb : !pto.tile_buf<vec, 16x16xf16>)
```

When `cache_policy` is absent or `default`, the transfer uses the source address
unchanged. With `l2_bypass`, the transfer uses `src.address + offset`, where the
offset is measured in bytes regardless of the element type. The source view's
shape, strides, layout, and address for other operations remain unchanged. An
omitted or zero offset leaves the transfer address unchanged.

The optional `offset` clause follows any padding and initialization clauses and
precedes the optional tensor result type.

```mlir
pto.tload ins(%pv : !pto.partition_tensor_view<16x16xf16>)
          outs(%tb : !pto.tile_buf<vec, 16x16xf16>)
          {cache_policy = #pto.load_cache_policy<l2_bypass>}
          offset = %bypass_byte_offset : index
```

---

## `pto.tstore`

- **syntax:**
```mlir
pto.tstore ins(%src : !pto.tile_buf<...>)
           outs(%dst : !pto.partition_tensor_view<...>)
```
- **semantics:** Store a 2-D tile buffer back to a 2-D partition view. For each element `(i, j)` in the source valid region: `dst[i, j] = src[i, j]`.

**Parameter Table:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | `pto.tile_buf` | Source tile buffer. |
| `dst` | `PartitionTensorViewType` | Destination partition view. |

**Constraints:**

- `src` must be `!pto.tile_buf`, `dst` must be `!pto.partition_tensor_view`.
- Static dst shape dims and static src valid-shape dims must be positive.
- `src.loc ∈ {vec, mat, acc}`.
- For `loc=vec` / `loc=mat`: src element type ∈ `{i8, i16, i32, i64, f16, bf16, f32}`; src/dst element bitwidth must match.
- For `loc=acc`:
  - src element type must be `i32` or `f32`.
  - dst element type ∈ `{i32, f32, f16, bf16}`.

**Pipeline:**

- `src.loc=acc` uses **PIPE_FIX**.
- `src.loc=vec` / `src.loc=mat` uses **PIPE_MTE3**.

**Example:**

```mlir
pto.tstore ins(%tb : !pto.tile_buf<vec, 16x16xf16>)
           outs(%pv : !pto.partition_tensor_view<16x16xf16>)
```
