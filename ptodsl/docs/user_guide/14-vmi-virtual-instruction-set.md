# 14. The Virtual Micro-instruction Set (VMI)

The Virtual Micro-instruction Set (VMI) is a logical SIMD vector instruction
set exposed through the `pto.vmi` namespace. It provides a complete set of
virtual micro-instructions for writing vectorized kernels directly against a
hardware-abstracted instruction set — load, store, compute, compare, reduce,
convert, rearrange, and predicate control.

Use `pto.vmi` when you want to:

- author kernels against a stable, logical vector instruction set
- write SIMD code that mirrors the formal VMI specification directly
- carry explicit logical vector and mask types in your authored code
- bypass the top-level PTODSL vector helpers and work one level closer to the
  hardware abstraction

VMI is not a replacement for the existing top-level vector helpers
(`pto.vadd`, `pto.vlds`, etc.). The two surfaces coexist: the top-level helpers
remain the established PTODSL vector programming surface, while `pto.vmi` is
the explicit, instruction-set-oriented alternative.

## 14.1 VMI logical types and value constructors

VMI exposes type descriptors for logical vectors and predicate masks, along
with SSA constructors for unspecified vector and mask values. The descriptors
carry the logical shape; the backend handles the physical register mapping.

### `pto.vmi.vreg_type(lanes, dtype) -> TypeDescriptor`

**Description**: Creates a logical VMI vector register type descriptor.
`lanes` is the logical lane count (not a physical register count). `dtype` is
a PTODSL element type token such as `pto.f32`, `pto.f16`, `pto.i32`, etc.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `lanes` | `int` | Logical lane count: standard counts `64/128/256`, or compact/partial counts `1/2/4/8`. See Constraints below |
| `dtype` | `DType` | Element type token (`pto.f32`, `pto.f16`, `pto.i32`, etc.) |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `type_descriptor` | VMI vreg type | Logical VMI vector type descriptor |

**Constraints**:

- Standard VMI lane counts are `64`, `128`, `256`; compact/partial lane
  counts are `1`, `2`, `4`, `8` — the logical value then occupies only part
  of one physical register.
- `lanes · bitwidth(dtype)` determines the physical register count
  `K = max(1, ⌈ lanes · bitwidth(dtype) / 2048 ⌉)`. Each physical register is
  256 B (2048 bits).
- Individual operations may impose additional operation-specific shape,
  layout, or mask restrictions on top of these lane counts; see each op's
  Constraints.
- Common legal combinations:

  | dtype | bitwidth | lanes per physical reg | example `lanes` |
  |-------|----------|------------------------|-----------------|
  | `f32`, `i32`, `ui32`, `si32` | 32 | 64 | 64, 128, 256 |
  | `f16`, `bf16`, `i16`, `ui16`, `si16` | 16 | 128 | 64, 128, 256 |
  | `i8`, `ui8`, `si8`, `fp8_e4m3`, `fp8_e5m2` | 8 | 256 | 64, 128, 256 |

- Compact/partial vectors with fewer than 2048 logical bits (for example,
  `vreg_type(64, pto.f16)` = 128 B) still occupy one physical register. Lanes
  outside the logical vector must be masked out.

**Example**:

```python
vec_f32 = pto.vmi.vreg_type(64, pto.f32)    # 1 physical reg (64 × 32b = 256B)
vec_i32 = pto.vmi.vreg_type(64, pto.i32)    # 1 physical reg
vec_f16 = pto.vmi.vreg_type(128, pto.f16)   # 1 physical reg (128 × 16b = 256B)
vec_f32_x2 = pto.vmi.vreg_type(128, pto.f32) # 2 physical regs (128 × 32b = 512B)
```

---

### `pto.vmi.mask_type(lanes) -> TypeDescriptor`

**Description**: Creates a logical VMI mask type descriptor. The predicate
granularity is always per-lane: one mask bit governs one vector lane.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `lanes` | `int` | Logical lane count. Must match the gated vector's lanes. See Constraints below |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `type_descriptor` | VMI mask type | Logical VMI mask type descriptor |

**Constraints**:

- `lanes` must match the lane count of the vector being gated. A
  `mask_type(64)` gates a `vreg_type(64, ...)`; a `mask_type(128)` gates a
  `vreg_type(128, ...)`.

**Example**:

```python
mask64 = pto.vmi.mask_type(64)    # type for a mask over 64 lanes
mask128 = pto.vmi.mask_type(128)  # type for a mask over 128 lanes
```

**About VMI layouts.** A VMI logical vector value may span `K` physical vector
registers (256 B each). PTOAS tracks the logical lane layout internally during
lowering; PTODSL does not expose layout selection on `pto.vmi.vreg_type(...)`,
`pto.vmi.mask_type(...)`, or their value constructors. Two common internal layouts are:

| Layout | Description |
|--------|-------------|
| `contiguous` (default) | Stride-1 mapping: lane `i` sits at position `i mod (2048/bitwidth(T))` within physical register `⌊i / (2048/bitwidth(T))⌋` |
| `deinterleaved` | Parity split: EVEN lanes occupy the first `K/2` physical registers, ODD lanes occupy the second `K/2`. This is the natural output layout of a widening `vcvt` (e.g., `f16 → f32`) |

Layouts are a lowering concern managed by `ptoas`. The system propagates
layouts automatically through Category A ops (most elementwise compute) and
inserts materialization at Category C boundaries. In day-to-day authoring you
do not spell layouts explicitly; declare the logical lane count and element
type and let PTOAS infer the internal layout.

### `pto.unspecified_value(type) -> SSA value`

Creates a typed vector or mask SSA value whose initial contents are
unspecified. Pass a VMI type descriptor such as `pto.vmi.vreg_type(...)` or
`pto.vmi.mask_type(...)`; physical `pto.vreg_type(...)` and `pto.mask_type(...)`
descriptors are also accepted. Define each lane or predicate bit before it can
affect an observable result.

```python
scratch = pto.unspecified_value(pto.vmi.vreg_type(64, pto.f32))
```

For convenience, the VMI namespace provides equivalent typed constructors:

```python
scratch = pto.vmi.vreg(64, pto.f32)
predicate = pto.vmi.mask(64)
```

These constructors produce SSA values, not type descriptors. Type descriptors
remain available as `pto.vmi.vreg_type(...)` and `pto.vmi.mask_type(...)`.
Use `pto.vmi.create_mask` when the desired mask is a prefix or grouped mask.

---

## 14.2 Load and store

The load/store family moves data between UB memory and VMI logical vector
registers. These are the primary entry and exit points for VMI vector data.

`vload` and `vstore` access one contiguous vector; `vstore_sqz` compresses the
mask-selected lanes into a dense store stream. The `group` and `block_stride`
parameters select row-strided and block-strided memory access for `vload` and
`vstore`.

### `vload`

### `pto.vmi.vload(source, offset, *, size) -> VRegType`
### `pto.vmi.vload(source, offset, *, size, group, stride) -> VRegType`
### `pto.vmi.vload(source, offset, *, size, block_stride) -> VRegType`

**Description**: Loads `size` contiguous elements from a UB pointer. The
element type is derived from the source pointer. Use `size=1` followed by
`vbrc` to broadcast a scalar.

**Common parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `source` | `PtrType` (ub) | UB source pointer |
| `offset` | `IndexLike` | Element offset into the source buffer |
| `size` | `int` | Logical result lane count |

**Bounded contiguous loads.** Public `size` values are
`1/2/4/8/64/128/256`. A one-lane load reads one scalar and requires only element
alignment and that scalar to be readable. For multi-element loads, address
alignment and readable extent are independent requirements:

- Payloads of at most 32 bytes require a provably 32-byte-aligned effective
  address and an entire readable 32-byte interval starting at that address.
- Payloads larger than 32 bytes but smaller than 256 bytes can use bounded
  block access when their byte count is a multiple of 32, their effective
  address is provably 32-byte aligned, and the whole payload is readable.
  Thus 64/128 `ui8` lanes read 64/128 bytes.

The effective address includes the element offset. Dynamic offsets can be
accepted when their alignment is provable; an unknown offset does not establish
alignment. Without that proof, or for a partial extra block, another supported
access sequence needs an independent proof that its complete physical read
range is safe. A raw UB pointer carries no allocation extent for that proof,
so unsupported cases are rejected at compilation. A consumer mask does not
shorten the read range. Full physical-register loads retain their existing rules.

**Grouped load**

Use this family for grouped row-strided accesses.

| Parameter | Type | Description |
|-----------|------|-------------|
| `group` | `int` | Number of groups |
| `stride` | `IndexLike` | Element stride between groups |

Grouped load behavior:

- `size > group`: full-group load. Each group contributes `size / group`
  elements.
- `size == group`: slot load. Each group contributes one scalar slot.
To broadcast one loaded scalar, load one lane and pass it to `vbrc`. For a
grouped broadcast, load one slot per group, then pass the slots to grouped
`vbrc`.

**Block-stride load**

Use this family for block-strided accesses.

| Parameter | Type | Description |
|-----------|------|-------------|
| `block_stride` | `int` | 16-bit block stride operand |

**Returns**: One VMI vector with `size` logical lanes.

**Examples**:

Continuous load:

```python
lhs = pto.vmi.vload(src_ptr, offset, size=64)
rhs = pto.vmi.vload(other_ptr, offset, size=64)
```

Broadcast a loaded scalar:

```python
scalar = pto.vmi.vload(src_ptr, offset, size=1)
bias = pto.vmi.vbrc(scalar, size=64)
```

Group-mode load:

```python
tile = pto.vmi.vload(
    src_ptr,
    offset,
    size=64,
    group=8,
    stride=row_stride,
)
```

Grouped broadcast:

```python
slots = pto.vmi.vload(src_ptr, offset, size=8, group=8, stride=row_stride)
grouped = pto.vmi.vbrc(slots, size=64, group=8)
```

Block-stride load:

```python
blocks = pto.vmi.vload(
    src_ptr,
    offset,
    size=64,
    block_stride=pto.i16(8),
)
```

**Constraints**:

- `size` is required for every `vload` form.
- `block_stride` mode is mutually exclusive with `group`.
- `stride` is only accepted when `group` is provided.

---

### `vstore`

### `pto.vmi.vstore(values, destination, offset, mask=None) -> None`
### `pto.vmi.vstore(values, destination, offset, *, group, stride) -> None`
### `pto.vmi.vstore(values, destination, offset, mask=None, *, block_stride) -> None`

**Description**: Writes one logical VMI vector to a UB pointer. A masked store
writes only the selected lanes.

**Common parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `values` | `VRegType` | One VMI vector to store |
| `destination` | `PtrType` (ub) | UB destination pointer |
| `offset` | `IndexLike` | Element offset into the destination buffer |
| `mask` | VMI mask or `None` | Optional predicate mask; omitted means all lanes are active |

**Stores are mask-governed.**

- Only the elements selected by `mask` are written; **inactive lanes are not
  written**, so the destination keeps its previous contents.
- There is no zero/merge switch: the micro store has no such control, so
  `vstore` takes **no `pmode` argument** (`pmode` remains available on the
  compute ops, where it selects the inactive-result behaviour).
- `pmode` is also not needed to describe store forms without a `mask`:
  group-mode store does not take a mask operand (all elements are written),
  and the other forms default to all-active when `mask` is omitted.

**Grouped store**

| Parameter | Type | Description |
|-----------|------|-------------|
| `group` | `int` | Number of groups |
| `stride` | `IndexLike` | Element stride between groups |

Group store writes one grouped logical stream. On the current VMI contract,
group-mode store does not take a mask operand.

**Block-stride store**

| Parameter | Type | Description |
|-----------|------|-------------|
| `block_stride` | `int` | 16-bit block stride operand |

**Returns**: None (side-effect operation).

**Examples**:

Continuous store:

```python
pto.vmi.vstore(vec, dst_ptr, offset, mask)
```

Group-mode store:

```python
pto.vmi.vstore(
    tile,
    dst_ptr,
    offset,
    group=8,
    stride=row_stride,
)
```

Block-stride store:

```python
pto.vmi.vstore(
    vec,
    dst_ptr,
    offset,
    mask,
    block_stride=pto.i16(8),
)
```

**Constraints**:

- `values` is one VMI vector.
- Group mode requires `group` and `stride`, and does not accept `mask`.
- `group` and `block_stride` are mutually exclusive.
- Block-stride lowering fixes the physical repeat stride to zero.

---

### `vstore_sqz`

### `pto.vmi.vstore_sqz(value, destination, offset, mask) -> PtrType`

**Description**: PTODSL wrapper for `pto.vmi.compress_store`. Compresses the
lanes selected by `mask` and writes them contiguously to UB starting at
`destination[offset]`. Active lanes are written in increasing logical lane
order with no gaps; inactive lanes are not written. The call returns the
destination write position after the stored elements (`destination + offset +
number of active lanes`) as an ordinary pointer of the destination type.

To append across loop iterations, compute the starting destination outside the
loop and pass offset `0` to the in-loop `vstore_sqz`, feeding the returned
position back as `destination`; this keeps one continuous stream across
iterations. Each call follows the pointer formula
`next = destination + offset + popcount(mask)`, so a nonzero offset passed inside
the loop is added on every iteration: with `offset = 1` and four active lanes
per iteration, the writes start at 1, 6, 11, .... A nonzero second offset
between chained calls is valid pointer arithmetic and starts a new stream.

Current lowering limitation: when a loop-carried stream is fused, a
loop-invariant offset is added only once before the loop instead of on every
iteration (the same example currently starts at 1, 5, 9). Do not rely on a
nonzero in-loop offset when a stream is fused; compute the initial address
outside the loop and use offset `0` inside it. The lowering fix is tracked in
[#1874](https://github.com/hw-native-sys/PTOAS/issues/1874).

A position may have only one continuing store consumer: a fork (including a
second `vstore_sqz` using the same position) or a non-store consumer
materializes the position, so a dynamic mask is rejected for that use. A
loop-carried stream also requires the call to execute unconditionally on every
iteration, the carried position to feed only stream members, the loop result to
be dead after the loop, and the offset to be loop invariant; a guarded call
falls back to materialization and rejects a dynamic mask.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `value` | `VRegType` | One VMI vector whose active lanes are stored |
| `destination` | `PtrType` (ub) | UB destination pointer; its element type must match `value` |
| `offset` | `IndexLike` | Element offset into the destination buffer |
| `mask` | `MaskType` | Governing predicate; its lane count must equal `value`'s lane count |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `position` | `PtrType` (ub) | Write position after the last compressed element; same type as `destination` |

**Example**: chain two compressed stores into one UB buffer. Each call writes
the five lanes selected by `mask`:

<!-- ptodsl-doc-test: {"mode":"compile","symbol":"vmi_vstore_sqz_chain","compile":{}} -->
```python
from ptodsl import pto

@pto.jit(target="a5", backend="vpto", mode="explicit")
def vmi_vstore_sqz_chain():
    dst = pto.alloc_tile(shape=[1, 128], dtype=pto.f32)
    with pto.vecscope():
        zero = pto.const(0, dtype=pto.index)
        mask = pto.vmi.create_mask(5, size=64)

        first = pto.vmi.vbrc(pto.f32(0.0), size=64)
        second = pto.vmi.vbrc(pto.f32(1.0), size=64)

        position = pto.vmi.vstore_sqz(first, dst.as_ptr(), zero, mask)
        final_position = pto.vmi.vstore_sqz(second, position, zero, mask)
```

**Constraints**:

- `mask` must have the same logical lane count as `value`; a mismatch raises
  `ValueError`.
- If the mask carries concrete granularity, it must match the element width of
  `value`; if mask and value carry assigned layouts, the layouts must match.
- Supported element types are `i8`/`si8`/`ui8`,
  `i16`/`si16`/`ui16`/`f16`/`bf16`, `i32`/`si32`/`ui32`/`f32`, and `tf32`.
  Packed and low-precision types (`fp8_e4m3`/`fp8_e5m2` variants,
  `hif8`/`hif8x2`, `f4` variants, `bf16x2`, and similar) are rejected.
- `destination` must be a UB pointer (`PtrType`) whose element type matches
  `value`. A non-`PtrType` destination, a non-UB pointer, or an element-type
  mismatch raises `TypeError`.
- The result has the same pointer type as `destination`.
- Current implementation limit: the lowering accepts one contiguous full
  physical carrier per call: 64 lanes for 32-bit elements, 128 lanes for 16-bit
  elements, or 256 lanes for 8-bit elements. Partial carriers, multi-part
  values, and non-contiguous layouts are unsupported.

---

## 14.3 Index generation and broadcast

These instructions produce a new logical vector from a scalar seed — either as
a lane-wise ramp or a uniform broadcast.

### `pto.vmi.vci(base, *, size, order=None, group=None) -> VRegType`

**Description**: Builds a logical lane-wise index ramp starting from a scalar
base value. Use it when you need an index vector for lane addressing,
gather/scatter offsets, or dynamic lane selection. With `group=C`, the logical
vector is split into C equal groups and the ramp restarts from `base` in every
group. `group=1` is exactly equivalent to omitting `group`, including logical
tails that do not evenly tile the physical vector length.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `base` | `ScalarType` | Typed scalar starting value for the ramp |
| `size` | `int` | Logical lane count of the result vector |
| `order` | `str` or `None` | Ramp order: `"ASC"` for ascending (default if omitted), or `"DESC"` for descending |
| `group` | `int` or `None` | Optional number of equal groups. Values greater than one produce a group-periodic ramp; `1` is equivalent to no grouping. |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `idx` | `VRegType` | Lane-wise index vector |

**Example**:

```python
idx = pto.vmi.vci(pto.i32(0), size=64, order="ASC")
out = pto.vmi.vselr(src, idx)
```

```python
# [0..31 | 0..31]
idx = pto.vmi.vci(pto.i32(0), size=64, group=2)

# Identical to an ungrouped 100-lane continuous ramp: [0..99].
tail = pto.vmi.vci(pto.i32(0), size=100, group=1)
```

**Constraints**:
- `base` must already carry a scalar dtype. A plain Python literal like `0`
  is ambiguous, so use `pto.i32(0)`, `pto.i16(0)`, `pto.f16(0.0)`, or
  `pto.f32(0.0)`.
- `size` determines the logical lane count of the result vector.

---

### `pto.vmi.vbrc(value, *, size) -> VRegType`
### `pto.vmi.vbrc(value, *, size, group) -> VRegType`

**Description**: Broadcasts a scalar value (or a compact group-shaped input)
across all lanes of a logical vector.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `value` | `ScalarType` or `VRegType` | Scalar to broadcast, or a compact VMI vector for grouped broadcast |
| `size` | `int` | Logical lane count of the expanded result |
| `group` | `int` or `None` | Group count for grouped broadcast. When provided, `value` is treated as a compact group-shaped input and expanded accordingly |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Broadcast vector |

**Example** — scalar broadcast:

```python
bias = pto.vmi.vbrc(pto.f32(0.0), size=64)
```

**Example** — grouped broadcast:

```python
expanded = pto.vmi.vbrc(compact, size=256, group=8)
```

**Constraints**:
- `value` must already carry a scalar dtype or be a VMI vector. A plain Python
  literal like `0.0` is ambiguous, so use `pto.f32(0.0)` or `pto.i32(23)`.
- When `group` is provided, `value` must be a VMI vector whose lane count
  matches the group count.

---

## 14.4 Elementwise compute

Elementwise instructions operate lane-by-lane on one or two VMI vector
operands. They form the arithmetic core of VMI SIMD kernels.

### 14.4.1 Binary vector-vector

#### `pto.vmi.vadd(lhs, rhs, mask=None, *, pmode=None) -> VRegType`
#### `pto.vmi.vsub(lhs, rhs, mask=None, *, pmode=None) -> VRegType`
#### `pto.vmi.vmul(lhs, rhs, mask=None, *, pmode=None) -> VRegType`
#### `pto.vmi.vdiv(lhs, rhs, mask=None, *, precision=None, pmode=None) -> VRegType`
#### `pto.vmi.vmax(lhs, rhs, mask=None, *, pmode=None) -> VRegType`
#### `pto.vmi.vmin(lhs, rhs, mask=None, *, pmode=None) -> VRegType`
#### `pto.vmi.vand(lhs, rhs, mask=None, *, pmode=None) -> VRegType`
#### `pto.vmi.vor(lhs, rhs, mask=None, *, pmode=None) -> VRegType`
#### `pto.vmi.vxor(lhs, rhs, mask=None, *, pmode=None) -> VRegType`
#### `pto.vmi.vshl(lhs, rhs, mask=None, *, pmode=None) -> VRegType`
#### `pto.vmi.vshr(lhs, rhs, mask=None, *, pmode=None) -> VRegType`

**Description**: These are element-wise binary operations. For `pto.vmi.vadd`,
when `rhs` is a VMI vector, `result[i] = lhs[i] + rhs[i]` and the VMI `vadd`
operation is emitted. When `rhs` is a scalar, the scalar is applied to every
lane and the VMI `vadds` operation is emitted. For commutative operations
(`vadd`, `vmul`, `vmax`, and `vmin`), a scalar `lhs` with a vector `rhs` is also
accepted and normalized to the corresponding vector-scalar operation. The
other operations require a VMI vector `rhs`. Operations are restricted to lanes where `mask[i]` is true
(or all lanes when `mask` is omitted and the selected form permits an omitted
mask).

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `lhs` | `VRegType` | First operand vector |
| `rhs` | `VRegType` or `ScalarType` | Second vector operand or scalar addend |
| `mask` | VMI mask or `None` | Optional predicate mask gating lane participation |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` writes 0 to predicate-inactive lanes |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Result vector (same shape and element type as `lhs`) |

**Example**:

```python
out = pto.vmi.vadd(lhs, rhs, mask)
out = pto.vmi.vmul(scale, data, full_mask)
```

**Constraints**:
- For vector-vector form, `lhs` and `rhs` must have compatible shapes and
  element types.
- For vector-scalar form, the scalar is coerced to the element type of `lhs`.
- The result type is inferred from `lhs`.
- For bitwise ops (`vand`, `vor`, `vxor`, `vshl`, `vshr`), integer element
  types are expected. Floating-point usage is rejected.
- `vshr` performs arithmetic right shift for signed element types (`si*`) and
  logical right shift for unsigned (`ui*`) and signless (`i*`) element types.
- `vdiv` accepts `f16`, `f32`, and, on A5, signed, unsigned, or signless 16-bit
  and 32-bit integers. 

---

### 14.4.2 Carry-chain integer arithmetic

#### `pto.vmi.vaddc(lhs, rhs, mask) -> (VRegType, MaskType)`
#### `pto.vmi.vsubc(lhs, rhs, mask) -> (VRegType, MaskType)`
#### `pto.vmi.vaddcs(lhs, rhs, carry_in, mask) -> (VRegType, MaskType)`
#### `pto.vmi.vsubcs(lhs, rhs, carry_in, mask) -> (VRegType, MaskType)`

**Description**: 32-bit integer add / subtract with a per-lane carry predicate
as a second result. Every call returns a pair `(value, carry)`:

- `vaddc` returns `(sum, carry)`: `carry[i] = 1` when lane `i`'s addition
  produced a carry out of bit 31.
- `vsubc` returns `(difference, borrow_free)` with **not-borrow** semantics:
  the comparison is unsigned, `carry[i] = 1` means no borrow occurred, and
  `carry[i] = 0` means a borrow occurred.
- `vaddcs` / `vsubcs` additionally consume a `carry_in` mask so several lanes
  or words can be chained into multi-precision arithmetic. In `vsubcs`, each
  lane computes `lhs[i] - rhs[i] - (1 - carry_in[i])`; a carry-in of 0
  propagates a borrow, and the carry-out uses the same not-borrow encoding.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `lhs` | `VRegType` | First 32-bit integer operand vector |
| `rhs` | `VRegType` | Second operand vector, identical type to `lhs` |
| `carry_in` | VMI mask | Carry input mask (`vaddcs` / `vsubcs` only) |
| `mask` | VMI mask | **Required.** Predicate mask gating lane participation |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `value` | `VRegType` | Sum / difference vector, same type as `lhs` |
| `carry` | VMI mask | Per-lane carry (or not-borrow) output, same lane count as the data vectors |

**Example**:

```python
sum0, carry = pto.vmi.vaddc(lo_words_a, lo_words_b, mask)
sum1, carry2 = pto.vmi.vaddcs(hi_words_a, hi_words_b, carry, mask)
diff, borrow_free = pto.vmi.vsubc(a, b, mask)
```

**Constraints**:
- `lhs` and `rhs` must be identical 32-bit integer VMI vectors (`i32`, `si32`,
  or `ui32` elements).
- `mask`, `carry`, and `carry_in` all use the same logical lane count and
  layout as the data vectors, and all physical mask parts use `b32`
  granularity.
- `carry_in` must have the identical VMI mask type as `mask`.
- These operations do not take `pmode`; the carry output follows the mask.

---

### 14.4.3 Unary vector

#### `pto.vmi.vabs(source, mask=None, *, pmode=None) -> VRegType`
#### `pto.vmi.vneg(source, mask=None, *, pmode=None) -> VRegType`
#### `pto.vmi.vrelu(source, mask=None, *, pmode=None) -> VRegType`
#### `pto.vmi.vexp(source, mask=None, *, pmode=None) -> VRegType`
#### `pto.vmi.vln(source, mask=None, *, pmode=None) -> VRegType`
#### `pto.vmi.vsqrt(source, mask=None, *, pmode=None) -> VRegType`
#### `pto.vmi.vnot(source, mask=None, *, pmode=None) -> VRegType`
#### `pto.vmi.vnot(source) -> MaskType` (predicate complement form)

**Description**: Element-wise unary operation: `result[i] = op(source[i])` for
active lanes. `vrelu` = `max(0, x)`, `vnot` = bitwise NOT (integer types
only).

`vnot` has a second, predicate form: when `source` is a VMI mask value,
`pto.vmi.vnot(source)` returns the per-lane predicate complement as a mask
(`result[i] = 1 - source[i]`). In this form the operand and the result are
both masks, and a governing `mask` argument and `pmode` are not accepted —
passing either is an error.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `source` | `VRegType` or VMI mask | Input vector; a mask value selects the predicate complement form |
| `mask` | VMI mask or `None` | Optional predicate mask gating lane participation (vector form only) |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` writes 0 to predicate-inactive lanes (vector form only) |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` or VMI mask | Result vector, or the complement mask in the predicate form |

**Example**:

```python
activated = pto.vmi.vrelu(src, mask)
inverted = pto.vmi.vnot(int_vec)
inv_pred = pto.vmi.vnot(sel_mask)  # predicate complement: MaskType -> MaskType
```

---

### 14.4.4 Vector-scalar

Formal `pto.vmi` vector-scalar ops in VMI v0.1:

#### `pto.vmi.vadds(source, scalar, mask, *, pmode=None) -> VRegType` (deprecated)
#### `pto.vmi.vmuls(source, scalar, mask, *, pmode=None) -> VRegType` (deprecated)
#### `pto.vmi.vmaxs(source, scalar, mask, *, pmode=None) -> VRegType` (deprecated)
#### `pto.vmi.vmins(source, scalar, mask, *, pmode=None) -> VRegType` (deprecated)
#### `pto.vmi.vshls(source, scalar, mask, *, pmode=None) -> VRegType` (deprecated)
#### `pto.vmi.vshrs(source, scalar, mask, *, pmode=None) -> VRegType` (deprecated)

These `*s` functions remain available as compatibility entry points and emit a
`PTODSLDeprecationWarning`. Use the matching unified entry point for new
PTODSL code, for example `pto.vmi.vmul(source, scalar, mask)` or
`pto.vmi.vshr(source, scalar, mask)`. The warning applies only to the Python
compatibility entry points; the underlying VMI `vadds`, `vmuls`, `vmaxs`,
`vmins`, `vshls`, and `vshrs` operations remain part of the instruction set
and are unchanged.

The following are **PTODSL syntax sugar** — convenience wrappers provided by the
PTODSL authoring layer. They have **no corresponding VMI instruction**; PTODSL lowers
each to an equivalent physical `pto.*` form (e.g., `pto.vsubs` lowers to `pto.vadds` with a
negated scalar). Users may freely use these spellings in PTODSL programs, but tooling and
the VMI v0.1 spec only recognize the formal `pto.vmi.*` ops listed above.

#### `pto.vsubs(source, scalar, mask) -> VRegType`
#### `pto.vands(source, scalar, mask) -> VRegType`
#### `pto.vors(source, scalar, mask) -> VRegType`
#### `pto.vxors(source, scalar, mask) -> VRegType`

**Description**: Element-wise operation with a uniform scalar second operand:
`result[i] = source[i] <op> scalar`. The scalar is broadcast to all active
lanes.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `source` | `VRegType` | Input vector |
| `scalar` | `ScalarType` | Scalar operand (Python number or PTODSL scalar). For `vshls` and `vshrs`, this is a signless `i16` shift amount; other operations coerce it to the vector element type |
| `mask` | VMI mask | **Required.** Predicate mask gating lane participation |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` writes 0 to predicate-inactive lanes |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Result vector (same shape and element type as `source`) |

**Example**:

```python
scaled = pto.vmi.vmuls(data, 0.5, full_mask)
shifted = pto.vsubs(scores, row_max, col_mask)
```

**Constraints**:
- `mask` is always required for vector-scalar ops — unlike binary and unary
  ops, there is no mask-optional form.
- `vshls` and `vshrs` coerce `scalar` to signless `i16`; its type is
  independent of the source element type. Other vector-scalar ops coerce
  `scalar` to match the element type of `source`.
- `vsubs`, `vands`, `vors`, and `vxors` are PTODSL convenience spellings, not
  dedicated formal `pto.vmi` instructions in VMI v0.1.
- `vdivs` is listed for symmetry with `vdiv`, but it is not currently surfaced
  as a PTODSL API and is not part of the formal VMI v0.1 instruction set.

---

## 14.5 Compare and select

Compare instructions produce logical VMI masks from vector data. Select
instructions consume masks to pick between values lane by lane.

### `pto.vmi.vcmp(lhs, rhs, seed, cmp, *, pmode=None) -> MaskType`

**Description**: Element-wise vector-vector comparison producing a VMI mask:
`result[i] = seed[i] ? (lhs[i] <cmp> rhs[i]) : 0`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `lhs` | `VRegType` | First operand vector |
| `rhs` | `VRegType` | Second operand vector |
| `seed` | VMI mask | Seed mask gating which lanes participate |
| `cmp` | `str` | Comparison predicate. VMI accepts bare predicates `"eq"`, `"ne"`, `"lt"`, `"le"`, `"gt"`, `"ge"`. Floating-point compares also accept ordered forms `"oeq"`, `"one"`, `"olt"`, `"ole"`, `"ogt"`, `"oge"` |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` writes 0 to predicate-inactive lanes |
**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `pred` | VMI mask | Result predicate mask (same granularity and lane count as `seed`) |

---

### `pto.vmi.vcmps(source, scalar, seed, cmp, *, pmode=None) -> MaskType`

**Description**: Vector-scalar comparison: `result[i] = seed[i] ? (source[i] <cmp> scalar) : 0`.
The scalar is broadcast to all lanes.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `source` | `VRegType` | Input vector |
| `scalar` | `ScalarType` | Scalar operand (coerced to the vector element type) |
| `seed` | VMI mask | Seed mask gating lane participation |
| `cmp` | `str` | Comparison predicate. Same accepted spellings as `vcmp` |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` writes 0 to predicate-inactive lanes |
**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `pred` | VMI mask | Result predicate mask |

**Example**:

```python
pred = pto.vmi.vcmp(lhs, rhs, seed_mask, "gt")
pred2 = pto.vmi.vcmps(src, 0.0, seed_mask, "ge")
```

---

### `pto.vmi.vsel(mask, true_value, false_value, *, pmode=None) -> VRegType`

**Description**: Per-lane ternary select: `result[i] = mask[i] ? true_value[i] : false_value[i]`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `mask` | VMI mask | Selection predicate |
| `true_value` | `VRegType` | Value taken when mask is true |
| `false_value` | `VRegType` | Value taken when mask is false |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` writes 0 to predicate-inactive lanes |
**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Selected vector |

---

### `pto.vmi.vselr(source, index) -> VRegType`

**Description**: Dynamic per-lane selection from a source vector using an
index vector: `result[i] = source[index[i]]`. This is a gather-style select
within a single vector register.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `source` | `VRegType` | Source vector to select from |
| `index` | `VRegType` | Integer index vector (per-lane source lane indices) |
**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Selected vector |

**Example**:

```python
out = pto.vmi.vselr(src, idx)
```

**Constraints**:
- The result type is inferred directly from `source`.
- `index` must be an integer-typed VMI vector.
- Source and index element storage widths must match and be 8, 16, or 32 bits.
- Source, index, and result must use contiguous layout. The supported shapes
  are exactly 256 lanes for 8-bit elements, 128 lanes for 16-bit elements, or
  64 lanes for 32-bit elements.
- Every index value must identify a valid lane in `source`; out-of-range index
  behavior is unspecified.

---

## 14.6 Reduction

Reduction instructions collapse a logical vector along its lane dimension,
producing a smaller logical result.

### `pto.vmi.vcadd(source, mask, *, group=None, reassoc, pmode=None) -> VRegType`
### `pto.vmi.vcmax(source, mask, *, group=None, pmode=None) -> VRegType`
### `pto.vmi.vcmin(source, mask, *, group=None, pmode=None) -> VRegType`

**Description**: Full-vector or grouped reduction. `vcadd` computes the sum,
`vcmax` / `vcmin` return the maximum / minimum value per group (no index). When
`group` is omitted (or `None`), the reduction is across the full vector and
the result lane count is 1. When `group` is provided, the vector is
partitioned into that many equal-sized groups and a separate reduction is
performed per group.

**Supported source types for all three operations**: `i16`/`si16`/`ui16`,
`i32`/`si32`/`ui32`, `f16`, and `f32`. BF16, all FP8 variants, and HiF8
raise `TypeError` before an operation is emitted. VMI eight-bit integer inputs
retain the `ValueError` diagnostic `8-bit integer reductions are not supported`. Convert
inputs explicitly, for example with `pto.vmi.vcvt(src, to_dtype=pto.f32)`,
before reduction. No implicit widening or final low-precision rounding is
provided for floating-point inputs. Explicitly sign- or zero-extend 8-bit
integers to 16/32 bits before reducing, including singleton groups.

The physical `pto.vcadd/vcmax/vcmin` entry points accept the same source types.
VMI results keep the source element width, whereas physical `pto.vcadd`
widens 16-bit integers to 32 bits. Accepted source types still obey the
[VMI reduction shape and layout limits](../../../docs/isa/vmi-isa/05-reduce.md).

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `source` | `VRegType` | Input vector |
| `mask` | VMI mask | **Required.** Predicate mask gating lane participation |
| `group` | `int` or `None` | Number of groups for per-group reduction. `None` means full-vector reduction |
| `reassoc` | `bool` | For `vcadd` on floating-point data only: must be spelled explicitly as `True`; `False` is rejected. On integer `vcadd`, `True` is accepted but the attribute is ignored |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` writes 0 to predicate-inactive lanes |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Reduced vector |

**Example** — full-vector reduction:

```python
total = pto.vmi.vcadd(src, mask, reassoc=True)
peak = pto.vmi.vcmax(src, mask)
```

**Example** — grouped reduction:

```python
group_max = pto.vmi.vcmax(
    src,
    mask,
    group=8,
)
```

**Constraints**:
- `mask` is always required.
- PTODSL infers the result type automatically: full-vector reduction returns
  `!pto.vmi.vreg<1xT>`, and grouped reduction returns `!pto.vmi.vreg<GxT>`,
  where `T` is the source element type and `G` is `group`.
- `reassoc` is only meaningful for `vcadd` on floating-point data.
  On integer `vcadd`, `True` is accepted but the attribute is ignored.
- Floating-point `vcadd` must spell `reassoc=True` explicitly at the PTODSL
  surface.
- `reassoc=False` is explicitly rejected: the VMI op encoding is
  presence-based, so a disabled flag cannot be represented — only
  `reassoc=True` is currently supported.

---

## 14.7 Conversion and reinterpretation

### `pto.vmi.vcvt(source, to_dtype, mask=None, *, rounding=None, saturate=None, pmode=None) -> VRegType`

**Description**: Numeric type conversion between VMI vector element types.
Converts the element type of `source` to the target element type. PTODSL
infers the result vector type from the source lane count/layout and `to_dtype`.
An optional `mask` restricts the conversion to the active source lanes; the
mask is carried as the predicate of the emitted `pto.vmi.vcvt` and reaches
`pto.vcvt` during lowering.

For `vcvt`, signless integer types (`i8`/`i16`/`i32`) are treated as
unsigned. Use `siN` types for signed conversion semantics.

Integer-to-integer conversions are limited to the supported VCVTII pairs:

- Widening: `ui8→ui16/ui32`, `si8→si16/si32`, `ui16→ui32`, and
  `si16→si32/ui32`. The `si16→ui32` conversion maps negative inputs to zero.
- Narrowing: `ui16→ui8`, `si16→ui8`, `ui32→ui8/ui16/si16`, and
  `si32→ui8/ui16/si16`, with `saturate="SAT"` or `"NOSAT"`.
- A signed 8-bit result from a 16/32-bit integer source is supported with
  `saturate="NOSAT"` and keeps the low 8 result bits. `saturate="SAT"` is
  rejected for these pairs.

Other integer width/sign pairs are rejected, even when the destination is
wider. A `vcvt` mask selects input lanes for both widening and narrowing; masked
off results are zero.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `source` | `VRegType` | Input vector (source element type) |
| `to_dtype` | `DType` | Target element type. PTODSL derives the result vector type from the source lane count/layout and this dtype |
| `mask` | VMI mask or `None` | Optional predicate over the source lanes. Omitted means all lanes are converted. Its lane count, granularity and layout follow `source` |
| `rounding` | rounding mode or `None` | Optional rounding mode token |
| `saturate` | `"SAT"`, `"NOSAT"`, or `None` | Saturation mode. For fp-narrow, int-narrow, and fp-to-int, `None` defaults to `"SAT"` |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` writes 0 to predicate-inactive lanes |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Converted vector |

**Example**:

```python
wide = pto.vmi.vcvt(src_f16, pto.f32)
narrow = pto.vmi.vcvt(src_f32, pto.f16)
partial = pto.vmi.create_mask(active_lanes, size=64)
masked = pto.vmi.vcvt(src_f32, pto.f16, partial)
```

**Constraints**:
- The optional `mask` gates lane conversion: a lane whose predicate bit is
  cleared produces `0` in the result. A masked conversion is therefore not a
  merge with the previous destination value, and it follows the same
  zero-inactive-lane contract as `pto.vcvt`.
- The mask's granularity is the source element width, and its lane count and
  layout must follow `source` because one predicate lane describes one source
  lane. The IR verifier rejects a mask that does not follow `source`, so
  PTODSL passes the mask through without re-deriving its type.
- Authored VMI IR requires explicit `"SAT"` or `"NOSAT"` for fp-narrow,
  int-narrow, and fp-to-int. PTODSL uses `"SAT"` when `saturate` is omitted
  for these directions.
- The source and target dtype pair must be legal for the target backend.
- For `f32 -> f8e4m3/f8e5m2`, PTODSL accepts `rounding="R"`, `"A"`, `"H"`,
  and `"Z"`; other low-level rounding tokens remain rejected on the VMI
  surface.

**Conversion contract** (`rounding` / `saturate` are per-row semantic
conditions; "forbidden" means passing the attribute is an error):

| Direction | `source` → `to_dtype` | `rounding` | `saturate` |
|---|---|---|---|
| fp widen | `f16→f32`, `bf16→f32`, `fp8_e4m3→f16`, `fp8_e4m3→bf16`, `fp8_e4m3→f32`, `fp8_e5m2→f16`, `fp8_e5m2→bf16`, `fp8_e5m2→f32` | forbidden | forbidden |
| fp widen (packed) | `f4E1M2x2→bf16x2`, `f4E2M1x2→bf16x2` | forbidden | forbidden |
| fp narrow | `f32→f16`, `f32→bf16`, `f32→fp8_e4m3`, `f32→fp8_e5m2`, `f16→fp8_e4m3`, `f16→fp8_e5m2`, `bf16→fp8_e4m3`, `bf16→fp8_e5m2` | optional `R`/`A`/`H`/`Z` | required `SAT`/`NOSAT` |
| fp narrow (same width) | `bf16→f16` | optional `R`/`A`/`H`/`Z` | required `SAT`/`NOSAT` |
| fp narrow (same width) | `f16→bf16` | optional `R`/`A`/`H`/`Z` | forbidden |
| fp narrow (packed) | `bf16x2→f4E1M2x2`, `bf16x2→f4E2M1x2` | optional `R`/`A`/`F`/`C`/`Z` (`H` rejected; omitted defaults to `"R"`) | forbidden |
| fp → si | `f32→si32`, `f32→si16`, `f16→si16`, `f16→si8`, `bf16→si32` | optional `R`/`A`/`F`/`C`/`Z` | required `SAT`/`NOSAT` |
| fp → si | `f16→si32` | optional `R`/`A`/`F`/`C`/`Z` | forbidden |
| fp → ui | `f16→ui8` | optional `R`/`A`/`F`/`C`/`Z` | required `SAT`/`NOSAT` |
| si → fp | `si32→f32`, `si8→f16` | forbidden | forbidden |
| int widen | any `si8/si16/si32`, `ui8/ui16/ui32` pair with a wider destination (e.g. `ui8→ui16`, `si16→si32`); same-width is rejected | forbidden | forbidden |
| int narrow | any `si8/si16/si32`, `ui8/ui16/ui32` pair with a narrower destination (e.g. `i32→i8`, `si32→si16`) | forbidden | required `SAT`/`NOSAT`; `si32→si8` accepts only `NOSAT` |

---

### `pto.vmi.vinterpret_cast(source, to_dtype) -> VRegType`

**Description**: Bitwise reinterpretation of a VMI vector under a different
element type. The logical bit pattern is unchanged; only the element type
annotation changes. This is a reinterpretation, not a numeric conversion.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `source` | `VRegType` | Input vector |
| `to_dtype` | `DType` | **Required.** Target element type. PTODSL preserves the vector's total bit footprint and derives the target lane count |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Reinterpreted vector |

**Example**:

```python
as_i32 = pto.vmi.vinterpret_cast(src, pto.i32)
as_f16 = pto.vmi.vinterpret_cast(src, pto.f16)  # 64xf32 -> 128xf16
```

**Constraints**:
- `to_dtype` is always required — PTODSL must not guess a reinterpretation
  target element type.
- The target lane count is `source_lanes * source_element_bits /
  target_element_bits`; this value must be integral.

---

## 14.8 SFU, fused, and indexed memory instructions

This family covers special-function-unit ops, fused multiply-accumulate forms,
and indexed memory access (gather, scatter, histogram). They go beyond simple
elementwise arithmetic.

### `pto.vmi.vexpdif(x, max_value, mask, *, pmode=None) -> VRegType`

**Description**: Computes `exp(x[i] - max_value[i])` for active lanes — the
stable softmax numerator.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `x` | `VRegType` | Input vector with `f16` or `f32` elements |
| `max_value` | `VRegType` | Maximum value vector with the same type as `x` |
| `mask` | VMI mask | **Required.** Predicate mask gating lane participation |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` (default) zeros inactive lanes |
**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | `exp(x - max_value)` with the same logical lane count and `f32` elements |

---

### `pto.vmi.vaxpy(x, acc, alpha, mask, *, pmode=None) -> VRegType`

**Description**: Fused multiply-add: `result[i] = alpha * x[i] + acc[i]`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `x` | `VRegType` | Input vector |
| `acc` | `VRegType` | Accumulator vector |
| `alpha` | `ScalarType` | Scalar multiplier (coerced to the element type of `x`) |
| `mask` | VMI mask | **Required.** Predicate mask |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` writes 0 to predicate-inactive lanes |
**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | `alpha * x + acc` |

---

### `pto.vmi.vlrelu(x, slope, mask, *, pmode=None) -> VRegType`

**Description**: Leaky ReLU: `result[i] = x[i] >= 0 ? x[i] : slope * x[i]`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `x` | `VRegType` | Input vector |
| `slope` | `ScalarType` | Negative-slope multiplier (coerced to the element type of `x`) |
| `mask` | VMI mask | **Required.** Predicate mask |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` writes 0 to predicate-inactive lanes |
**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Leaky ReLU result |

---

### `pto.vmi.vprelu(x, alpha, mask, *, pmode=None) -> VRegType`

**Description**: Parametric ReLU with a per-lane vector alpha:
`result[i] = x[i] >= 0 ? x[i] : alpha[i] * x[i]`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `x` | `VRegType` | Input vector |
| `alpha` | `VRegType` | Per-lane slope vector |
| `mask` | VMI mask | **Required.** Predicate mask |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` writes 0 to predicate-inactive lanes |
**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Parametric ReLU result |

---

### `pto.vmi.vmull(a, b, mask, *, pmode=None) -> (VRegType, VRegType)`

**Description**: Widening multiply for 32-bit integer vectors. PTODSL returns
a `(low, high)` pair of 32-bit VMI vectors; `low` carries the lower 32 bits
and `high` carries the upper 32 bits. Signedness follows the inputs.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `a` | `VRegType` | First `i32` or `ui32` operand vector |
| `b` | `VRegType` | Matching second operand vector |
| `mask` | VMI mask | **Required.** Predicate mask |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` writes 0 to predicate-inactive lanes |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `low` | `VRegType` | Lower 32 bits of the widened product |
| `high` | `VRegType` | Upper 32 bits of the widened product |

**Example**:

```python
low, high = pto.vmi.vmull(a32, b32, mask)
```

**Constraints**:
- `a` and `b` must be identical 32-bit integer VMI vectors.
- `low` and `high` each have the same lane count and signedness as `a`.

### `pto.vmi.vmula(acc, lhs, rhs, mask, *, pmode=None) -> VRegType`

**Description**: Fused multiply-accumulate: `result = acc + (lhs * rhs)`.
The accumulator is both the input and the result value.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `acc` | `VRegType` | Accumulator vector |
| `lhs` | `VRegType` | First multiply operand |
| `rhs` | `VRegType` | Second multiply operand |
| `mask` | VMI mask | **Required.** Predicate mask |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` writes 0 to predicate-inactive lanes |
**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Accumulator after the multiply-add |

**Constraints**:
- `acc`, `lhs`, `rhs`, and `result` must have identical VMI vreg types.
- Supported element types are `i8`–`i32`, `f16`, `bf16`, and `f32`.

---

### `pto.vmi.vdhist(acc, source, mask) -> VRegType`

**Description**: Distribution histogram (dhistv2). Counts per-bin
occurrences of `source` values and adds them to the accumulator `acc`,
producing a 128- or 256-bin unsigned 16-bit result.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `acc` | `VRegType` | Accumulator vector (128×ui16 or 256×ui16) |
| `source` | `VRegType` | Source values (N×ui8) |
| `mask` | VMI mask | **Required.** Predicate mask (b8 granularity) |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Distribution histogram counts per bin |

**Constraints**:
- PTODSL infers the result vector type from `acc`; it must be the matching
  128×ui16 or 256×ui16 histogram accumulator layout.
- `source` and `mask` must have equal logical lane counts, chosen from
  `1/2/4/8/64/128/256`. PTODSL raises `ValueError` for other counts before
  emitting the operation. Histogram bin count is independent of source lanes.
- The logical mask is `pred` (assigned to b8); physical padding lanes do not
  contribute to the histogram.

---

### `pto.vmi.vchist(acc, source, mask) -> VRegType`

**Description**: Cumulative histogram (chistv2 half-axis). Same signature
as `vdhist` but each bin accumulates the sum of counts for all bins ≤ its index
(cumulative / prefix-sum semantics).

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `acc` | `VRegType` | Accumulator vector (128×ui16 or 256×ui16) |
| `source` | `VRegType` | Source values (N×ui8) |
| `mask` | VMI mask | **Required.** Predicate mask (b8 granularity) |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Cumulative histogram counts per bin |

**Constraints**:
- PTODSL infers the result vector type from `acc`; it must be the matching
  128×ui16 or 256×ui16 histogram accumulator layout.
- `source` and `mask` must have equal logical lane counts, chosen from
  `1/2/4/8/64/128/256`. PTODSL raises `ValueError` for other counts before
  emitting the operation. Histogram bin count is independent of source lanes.
- The logical mask is `pred` (assigned to b8); physical padding lanes do not
  contribute to the histogram.

---

### `pto.vmi.vgather(source, offsets, mask, *, pmode=None) -> VRegType`

**Description**: Indexed gather from a UB pointer using per-lane element
offsets. Only masked-on lanes participate; masked-off lanes are written as 0
(zero fill), consistent with `pmode="zero"`.

Signed and signless offsets preserve their bits when interpreted as unsigned
element positions. For example, the signed byte bit pattern `0x80` selects
element 128, and the signed 16-bit pattern `0x8000` selects element 32768,
including for 32-bit sources. Normalization and zero-extension do not clamp or
check bounds; active offsets must refer to valid elements. The same offset
semantics apply to `pto.vmi.vscatter`.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `source` | `PtrType` (ub) | UB source pointer |
| `offsets` | `VRegType` | Per-lane element offsets. Signed/signless integer offsets are first interpreted as same-width unsigned. For 32-bit sources, 8/16-bit offsets are then zero-extended to `ui32`; for 8/16-bit sources, 8-bit offsets are zero-extended to `ui16`. Wider offsets are never implicitly narrowed. |
| `mask` | VMI mask | **Required.** Predicate mask gating lane participation |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` writes 0 to predicate-inactive lanes |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Gathered vector |

**Constraints**:
- PTODSL infers the result lane count from `offsets` and the element type
  from `source`.
- The offset element width selects the gather path: B32 (`i32`/`ui32`
  offsets) gathers `i32`/`ui32`/`f32` elements; B16 (`i16`/`ui16` offsets)
  gathers `i16`/`ui16`/`f16`/`bf16` elements. 8-bit integer sources are
  gathered through the B16 path with zero extension: an `i8` source yields an
  `i16` result and a `ui8` source yields a `ui16` result.

---

### `pto.vmi.vgatherb(source, offsets, mask, *, pmode=None) -> VRegType`

> **Deprecated**: `pto.vmi.vgatherb` is deprecated and may be removed in a
> future release. Prefer `pto.vmi.vgather` on aligned B16/B32 offsets.

**Description**: Block gather from a UB pointer. Each participating lane
gathers one 32-byte block using byte-level offsets.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `source` | `PtrType` (ub) | UB source pointer |
| `offsets` | `VRegType` | Per-lane byte offsets (integer VMI vector) |
| `mask` | VMI mask | **Required.** Predicate mask |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` writes 0 to predicate-inactive lanes |
**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `result` | `VRegType` | Block-gathered vector |

**Constraints**:
- PTODSL infers the result element type from `source`.
- PTODSL infers the result lane count, mask granularity, and layout match from
  `mask`.

---

### `pto.vmi.vscatter(value, destination, offsets, mask, *, pmode=None) -> None`

**Description**: Indexed scatter to a UB pointer. Writes vector lanes to
irregular memory locations using per-lane element offsets.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `value` | `VRegType` | Source vector to scatter |
| `destination` | `PtrType` (ub) | UB destination pointer |
| `offsets` | `VRegType` | Per-lane element offsets. Signed/signless integer offsets are first interpreted as same-width unsigned. For 32-bit values, 8/16-bit offsets are then zero-extended to `ui32`; for 8/16-bit values, 8-bit offsets are zero-extended to `ui16`. Wider offsets are never implicitly narrowed. |
| `mask` | VMI mask | **Required.** Predicate mask gating lane participation |
| `pmode` | `str` or `None` | Direct lowering accepts `None` or `"zero"`; inactive requests perform no write |

**Returns**: None (side-effect operation).

**Supported lane counts**: `value`, `offsets`, and `mask` must have the
same logical lane count, chosen from `1/2/4/8/64/128/256`. PTODSL rejects other
counts with `ValueError`, including `96`; this policy does not restrict compiler
internal VMI shapes. The three operands must lower to unit-stride contiguous
layouts and the destination must be a UB pointer. Active offsets must be valid.
Duplicate active offsets are allowed: when two or more active lanes share an offset
only one write is guaranteed and the written value is undefined; programs that need a
determinate value must use distinct offsets (or a deduplicating/atomic scheme).

B32 uses 32-bit indices and B16/B8 use 16-bit indices. B32/B16 partial physical
chunks intersect the user mask with a valid-lane prefix. Full chunks reuse the
original mask. B8 keeps dense logical bytes and a logical b8 mask; lowering
expands each group of at most 128 bytes into the low byte of 128 B16 request
slots, and unpacks the corresponding mask half to b16. A 256-lane byte scatter
therefore emits two physical request groups. Inactive and padding requests
perform no writes. `pmode=None` or `"zero"` use this path.

`create_mask(96, size=128)` is valid: 96 is the active prefix length, while 128
is the logical lane count. `create_mask(96, size=96)` is invalid.

**Example**:

```python
g = pto.vmi.vgather(src_ptr, offsets, mask)
pto.vmi.vscatter(value, dst_ptr, offsets, mask)
```

---

## 14.9 Predicate construction

VMI provides one surface API for creating predicate masks:
`create_mask(...)`. It covers both whole-vector prefix masks and grouped
prefix masks.

### `pto.vmi.create_mask(active_lanes, *, size) -> MaskType`
### `pto.vmi.create_mask(active_lanes, *, size, group) -> MaskType`

**Description**: Creates a prefix-style VMI mask where the first
`active_lanes` lanes are active and all remaining lanes are inactive. This is
the primary mask constructor for tail handling and partial-vector scenarios.

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `active_lanes` | `IndexLike` | Number of active lanes in the prefix |
| `size` | `int` | Total logical lane count |
| `group` | `int` or `None` | When provided, creates a grouped prefix mask instead of a whole-vector prefix mask. The group size is inferred as `size / group` |

**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `mask` | VMI mask | Prefix mask with `active_lanes` active lanes, either across the whole logical vector or within each group |

**Example**:

```python
full_mask = pto.vmi.create_mask(64, size=64)
tail_mask = pto.vmi.create_mask(remained, size=64)
group_mask = pto.vmi.create_mask(
    active_per_group,
    size=128,
    group=8,
)
```

**Constraints**:

- When `group` is present, `size` must be divisible by `group`. `group` is a
  logical mask group count: it is independent of layout `num_groups` and is
  not limited to the 1/2/4/8 groups accepted by grouped data operations such
  as `vload`, `vcmax`, and `vbrc`.
- In grouped form, `group_size` is inferred as `size / group`.
- In grouped form, `active_lanes` must be ≤ inferred `group_size`.
- On A5, a runtime grouped count supports b8, b16, and b32 consumers for
  contiguous, deinterleaved, and block-deinterleaved masks with unit lane
  stride and a power-of-two group size. A b32 consumer also supports
  group-slot masks with unit lane stride. For other group sizes, supply a
  compile-time constant count. More than eight logical groups do not add a
  contiguous-only restriction for mask producers.

---

## 14.10 Data rearrangement

Rearrangement instructions reorganize data between VMI vector registers
without touching memory. Both instructions are layout-transparent: the
outputs keep the lane count, element type, and vreg layout of the inputs.
They permute lane positions within the logical data stream; they do not
switch the vreg layout itself.

### `pto.vmi.vintlv(lhs, rhs, mask, *, pmode=None) -> (VRegType, VRegType)`

**Description**: Interleave two logical vectors lane-by-lane and return the
result as a pair: `low` contains the interleaved lower half, `high` contains
the upper half. For `i` in `[0, L/2)`:

```text
low[2*i]     = lhs[i]
low[2*i + 1] = rhs[i]
high[2*i]     = lhs[L/2 + i]
high[2*i + 1] = rhs[L/2 + i]
```

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `lhs` | `VRegType` | First source vector |
| `rhs` | `VRegType` | Second source vector |
| `mask` | VMI mask | **Required.** Predicate mask gating lane participation |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` writes 0 to predicate-inactive lanes |
**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `low` | `VRegType` | Interleaved lower half |
| `high` | `VRegType` | Interleaved upper half |

---

### `pto.vmi.vdintlv(lhs, rhs, mask, *, pmode=None) -> (VRegType, VRegType)`

**Description**: Deinterleave a previously interleaved vector pair. This is
the inverse of `vintlv`: it separates even-positioned and odd-positioned lanes
of the logical input stream into two output vectors. For `i` in `[0, L/2)`:

```text
even[i]       = lhs[2*i]
even[L/2 + i] = rhs[2*i]
odd[i]        = lhs[2*i + 1]
odd[L/2 + i]  = rhs[2*i + 1]
```

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `lhs` | `VRegType` | Lower half of the interleaved input |
| `rhs` | `VRegType` | Upper half of the interleaved input |
| `mask` | VMI mask | **Required.** Predicate mask gating lane participation |
| `pmode` | `str` or `None` | Optional predicate mode: `"zero"` writes 0 to predicate-inactive lanes |
**Returns**:

| Return Value | Type | Description |
|--------------|------|-------------|
| `even` | `VRegType` | Lanes from even interleaved positions |
| `odd` | `VRegType` | Lanes from odd interleaved positions |

**Example**:

```python
lo, hi = pto.vmi.vintlv(src, src, mask)
even, odd = pto.vmi.vdintlv(lo, hi, mask)
```

**Constraints**:
- `lhs` and `rhs` must have the same type.
- The `L/2` pairing above requires `L` to be even. The legal lane counts for
  `vintlv` and `vdintlv` are `2`, `4`, `8`, `64`, `128`, and `256`; a
  one-lane vector is not a legal input for these two instructions.
- The two returned vectors form one logical interleaved pair. Preserve their
  order when passing them to subsequent ops.

---

## 14.11 Result typing rules

VMI infers result types when the output shape is unambiguous from the inputs.
Some ops still need a small hint such as `size` or `to_dtype`, but the
surface no longer asks you to spell the full result type manually.

**Ops that infer their result type automatically**:

- Same-shape elementwise binary and unary ops: inferred from the first vector
  operand.
- `vaddc` / `vsubc` / `vaddcs` / `vsubcs`: inferred from `lhs`, returning a
  `(value, carry)` pair whose carry mask matches the data lane count.
- Vector-scalar ops: inferred from the source vector.
- `vci` / `vbrc`: inferred from the typed scalar or vector input plus `size`
  (and `group` for grouped broadcast).
- `vcmp` / `vcmps`: inferred from the `seed` mask.
- `vsel`: inferred from `true_value`.
- `vcadd`, `vcmax`, `vcmin`: inferred from the source vector and `group`.
- `vmull`: inferred from `a`, returning a `(low, high)` pair with the same 32-bit integer type.
- `vmula`: inferred from `acc`, preserving the accumulator type.
- `vdhist`, `vchist`: inferred from `acc`.
- `vgather`: inferred from the source element type and the `offsets` lanes.
- `vcvt` (when `to_dtype` is provided): inferred from the source lane count
  and target element type.
- `vload` (when `size` is provided): inferred from the source pointer element
  type and `size`.
- `vstore`: no result — side-effect only.
- `vstore_sqz`: returns a UB pointer of the destination type; inferred from `destination`.
- `vscatter`: no result — side-effect only.
- `vintlv` / `vdintlv`: inferred from the input vector types.
- `vmull`: both low/high result types are inferred from the two matching input
  vector types.

**Ops that infer when given the right hint**:

- `vcvt` requires `to_dtype`.
- `vinterpret_cast` requires `to_dtype`; its lane count is derived by
  preserving the source vector's total bit footprint.
- `vgatherb` *(deprecated)* is inferred from the source pointer element type and
  the mask.

---

## 14.12 Relationship to the top-level vector surface

`pto.vmi` and the top-level PTODSL vector helpers (`pto.vadd`, `pto.vlds`,
`pto.vcvt`, etc.) are two distinct authoring surfaces that coexist in PTODSL.

| Aspect | Top-level helpers | `pto.vmi` |
|--------|-------------------|-----------|
| Type system | `pto.vreg_type(...)` / `pto.mask_type(...)` | `pto.vmi.vreg_type(...)` / `pto.vmi.mask_type(...)` |
| Naming | `pto.vadd`, `pto.vlds` | `pto.vmi.vadd`, `pto.vmi.vload` |
| Style | PTODSL vector programming model | Formal VMI instruction set |
| Predicate creation | `pto.make_mask`, `pto.pset_b32` | `pto.vmi.create_mask` |
| Return model | Varies by op | Consistent: returns new value or `(values, ...)` tuple |

Key differences in practice:

- `pto.vmi.vreg_type(...)` and `pto.vmi.mask_type(...)` describe logical VMI
  types; `pto.unspecified_value(...)` creates a typed value for either a
  logical VMI or physical PTO vector/mask type.
- `pto.vmi.vreg(...)` and `pto.vmi.mask(...)` are convenient VMI value
  constructors.
- `pto.vmi.vadd(...)` is a formal VMI call, not a synonym for `pto.vadd(...)`.
- VMI operations return values rather than writing to destination buffers.

Choose one surface intentionally inside a given sub-kernel or helper region,
and keep the authored style consistent. Mixing both surfaces in the same
region is possible but makes the IR intent harder to follow.

---

## 14.13 Full example: elementwise vector pipeline

The following example shows a complete VMI pipeline: load, compute under mask,
and store back.

```python
from ptodsl import pto

@pto.jit(
    name="vmi_elementwise",
    target="a5",
    backend="vpto",
    mode="explicit",
    kernel_kind="vector",
    insert_sync=False,
)
def vmi_elementwise(
    src_ptr: pto.ptr(pto.f32, "ub"),
    dst_ptr: pto.ptr(pto.f32, "ub"),
    count: pto.i32,
    scale: pto.f32,
):
    full_mask = pto.vmi.create_mask(64, size=64)

    lhs = pto.vmi.vload(src_ptr, 0, size=64)
    rhs = pto.vmi.vload(src_ptr, 64, size=64)

    summed = pto.vmi.vadd(lhs, rhs, full_mask)
    scaled = pto.vmi.vmuls(summed, scale, full_mask)
    activated = pto.vmi.vrelu(scaled, full_mask)

    pto.vmi.vstore(activated, dst_ptr, 0, full_mask)
```

---

## 14.14 VMI instruction quick reference

| Category | Instructions |
|----------|-------------|
| Types | `vreg`, `mask` |
| Load / Store | `vload`, `vstore`, `vstore_sqz` |
| Index / Broadcast | `vci`, `vbrc` |
| Binary vector-vector | `vadd`, `vsub`, `vmul`, `vdiv`, `vmax`, `vmin`, `vand`, `vor`, `vxor`, `vshl`, `vshr` |
| Carry-chain integer | `vaddc`, `vsubc`, `vaddcs`, `vsubcs` |
| Unary vector | `vabs`, `vneg`, `vrelu`, `vexp`, `vln`, `vsqrt`, `vnot` |
| Vector-scalar | `pto.vmi.vadd(vector, scalar, mask)` emits `vadds`; other formal `pto.vmi` helpers are `vmuls`, `vmaxs`, `vmins`, `vshls`, `vshrs`; DSL convenience: `vsubs`, `vands`, `vors`, `vxors` |
| Compare / Select | `vcmp`, `vcmps`, `vsel`, `vselr` |
| Reduction | `vcadd`, `vcmax`, `vcmin` |
| Conversion | `vcvt`, `vinterpret_cast` |
| SFU / Fused | `vexpdif`, `vaxpy`, `vlrelu`, `vprelu`, `vmull`, `vmula` |
| Histogram | `vchist`, `vdhist` |
| Indexed memory | `vgather`, `vgatherb` *(deprecated)*, `vscatter` |
| Predicate construction | `create_mask` |
| Data rearrangement | `vintlv`, `vdintlv` |

All formally listed VMI instructions above are members of the `pto.vmi`
namespace. Entries explicitly labeled as DSL convenience spellings are PTODSL
authoring helpers and are not part of the formal `pto.vmi` v0.1 inventory.
